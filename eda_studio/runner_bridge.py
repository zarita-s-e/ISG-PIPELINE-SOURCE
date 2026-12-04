"""Safe `shell=False` CLI runner bridge, physical-core detector & overwrite guards (SPEC-EDA-V1.0 §2.5, §3.6.3).

Constructs explicit argument lists matching the real ``data_generation/cli.py``
subcommands (``prepare-ml``, ``audit``, ``generate``), guards against reusing
existing campaigns, existing projections, or sealed views, and runs jobs
non-blockingly with line-by-line stdout/stderr streaming and clean ``SIGTERM``
cancellation.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Deque, Dict, List, Literal, Mapping, Optional, Sequence, Union
import uuid

import psutil

from eda_studio import ImmutableArtifactError
from eda_studio.io_layer import (
    DEFAULT_PHYSICS_POOL_DIR,
    DEFAULT_PROJECTIONS_DIR,
    REPO_ROOT,
    _dir_is_sealed_on_disk,
    _json_marks_sealed,
    _registry_marks_campaign_sealed,
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class OverwriteGuardError(ImmutableArtifactError):
    """Raised when a job would overwrite an existing campaign, projection, or sealed view."""


# ---------------------------------------------------------------------------
# Physical Core Detection & Interpreter Discovery
# ---------------------------------------------------------------------------


def detect_physical_cores() -> int:
    """Return physical CPU core count (``psutil.cpu_count(logical=False) or 4``)."""
    cores = psutil.cpu_count(logical=False)
    if cores is None or int(cores) < 1:
        return 4
    return int(cores)


def default_python_executable(repo_root: Union[str, Path] = REPO_ROOT) -> str:
    """Return ``<repo_root>/venv/bin/python`` when present, else ``sys.executable``."""
    venv_py = Path(repo_root) / "venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return str(sys.executable)


# ---------------------------------------------------------------------------
# Identifier & Overwrite / Sealed Guards
# ---------------------------------------------------------------------------


def validate_safe_identifier(value: str, field_name: str) -> str:
    """Validate campaign_id / view_id / projection_tag to prevent path traversal or shell metachars."""
    text = str(value).strip()
    if not text or ".." in text or "/" in text or "\\" in text or not _IDENTIFIER_RE.match(text):
        raise ValueError(
            f"Invalid {field_name}={value!r}: must match {_IDENTIFIER_RE.pattern} "
            "and must not contain path separators or '..'."
        )
    return text


def is_view_sealed(physics_pool_dir: Union[str, Path], view_id: str) -> bool:
    """Return True if *view_id* itself or any campaign it references is sealed."""
    pool_dir = Path(physics_pool_dir)
    view_path = pool_dir / "views" / f"{view_id}.json"
    if not view_path.is_file():
        return False
    if _json_marks_sealed(view_path):
        return True
    try:
        doc = json.loads(view_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    reg_path = pool_dir / "pool_registry.json"
    for cid in doc.get("campaigns") or []:
        cid_s = str(cid)
        cdir = pool_dir / "campaigns" / cid_s
        if (
            _registry_marks_campaign_sealed(reg_path, cid_s)
            or _json_marks_sealed(cdir / "dataset_card.json")
            or _dir_is_sealed_on_disk(cdir)
        ):
            return True
    return False


def assert_campaign_and_view_fresh(
    physics_pool_dir: Union[str, Path],
    campaign_id: str,
    view_id: str,
    *,
    allow_existing_view: bool = False,
) -> None:
    """Block reuse of an existing ``campaign_id``, existing ``view_id``, or sealed view."""
    pool_dir = Path(physics_pool_dir)
    cid = validate_safe_identifier(campaign_id, "campaign_id")
    vid = validate_safe_identifier(view_id, "view_id")

    reg_path = pool_dir / "pool_registry.json"
    campaign_dir = pool_dir / "campaigns" / cid

    if _registry_marks_campaign_sealed(reg_path, cid) or _json_marks_sealed(
        campaign_dir / "dataset_card.json"
    ) or _dir_is_sealed_on_disk(campaign_dir):
        raise OverwriteGuardError(
            f"Campaign '{cid}' is sealed read-only and cannot be overwritten. "
            "Enter a fresh campaign_id."
        )

    if campaign_dir.exists():
        raise OverwriteGuardError(
            f"Campaign directory already exists: {campaign_dir}. "
            "Refusing to overwrite existing campaign_id; enter a fresh campaign_id."
        )

    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            existing_cids = {str(c.get("campaign_id")) for c in (reg.get("campaigns") or []) if isinstance(c, dict)}
            if cid in existing_cids:
                raise OverwriteGuardError(
                    f"Campaign '{cid}' is already registered in {reg_path}. "
                    "Enter a fresh campaign_id."
                )
        except OverwriteGuardError:
            raise
        except Exception:
            pass

    view_path = pool_dir / "views" / f"{vid}.json"
    if view_path.exists():
        if is_view_sealed(pool_dir, vid):
            raise OverwriteGuardError(
                f"View '{vid}' ({view_path}) is sealed and cannot be modified. "
                "Enter a fresh view_id."
            )
        if not allow_existing_view:
            raise OverwriteGuardError(
                f"View '{vid}' already exists at {view_path}. "
                "Enter a fresh view_id to avoid overwriting an existing view snapshot."
            )


def assert_projection_fresh(
    projections_dir: Union[str, Path],
    view_id: str,
    projection_tag: str,
) -> Path:
    """Block overwriting an existing ``<projections_dir>/<view_id>__<projection_tag>`` directory."""
    vid = validate_safe_identifier(view_id, "view_id")
    tag = validate_safe_identifier(projection_tag, "projection_tag")
    target = Path(projections_dir) / f"{vid}__{tag}"
    if target.exists():
        raise OverwriteGuardError(
            f"Projection directory already exists: {target}. "
            "Enter a fresh projection_tag to avoid overwriting existing shards."
        )
    return target


# ---------------------------------------------------------------------------
# Safe `shell=False` Command Builders Matching `data_generation/cli.py`
# ---------------------------------------------------------------------------


def build_prepare_ml_command(
    config_path: Union[str, Path],
    view_id: str,
    projection_tag: str,
    *,
    physics_pool_dir: Union[str, Path] = DEFAULT_PHYSICS_POOL_DIR,
    projections_dir: Union[str, Path] = DEFAULT_PROJECTIONS_DIR,
    python_executable: Optional[str] = None,
    check_overwrite: bool = True,
) -> List[str]:
    """Build explicit ``shell=False`` CLI args for ``python -m data_generation prepare-ml``."""
    cfg = Path(config_path)
    if not cfg.is_file():
        raise FileNotFoundError(f"Phase-2 YAML config not found: {cfg}")

    vid = validate_safe_identifier(view_id, "view_id")
    tag = validate_safe_identifier(projection_tag, "projection_tag")

    view_path = Path(physics_pool_dir) / "views" / f"{vid}.json"
    if not view_path.is_file():
        raise FileNotFoundError(f"Physics Pool view not found for prepare-ml: {view_path}")

    if check_overwrite:
        assert_projection_fresh(projections_dir, vid, tag)

    py_exe = str(python_executable or default_python_executable())
    return [
        py_exe,
        "-m",
        "data_generation",
        "prepare-ml",
        "--config",
        str(cfg),
        "--view-id",
        vid,
        "--projection-tag",
        tag,
        "--physics-pool-dir",
        str(physics_pool_dir),
        "--projections-dir",
        str(projections_dir),
    ]


def build_audit_command(
    view_id: str,
    projection_tag: str,
    *,
    physics_pool_dir: Union[str, Path] = DEFAULT_PHYSICS_POOL_DIR,
    projections_dir: Union[str, Path] = DEFAULT_PROJECTIONS_DIR,
    smoke_dataloader: bool = True,
    verify_steady_branch_grad: bool = True,
    production: bool = False,
    n_mhe_scenarios: int = 16,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Build explicit ``shell=False`` CLI args for ``python -m data_generation audit``."""
    vid = validate_safe_identifier(view_id, "view_id")
    tag = validate_safe_identifier(projection_tag, "projection_tag")
    n_mhe = int(n_mhe_scenarios)
    if n_mhe < 1:
        raise ValueError(f"n_mhe_scenarios must be >= 1, got {n_mhe}")

    py_exe = str(python_executable or default_python_executable())
    cmd: List[str] = [
        py_exe,
        "-m",
        "data_generation",
        "audit",
        "--view-id",
        vid,
        "--projection-tag",
        tag,
        "--physics-pool-dir",
        str(physics_pool_dir),
        "--projections-dir",
        str(projections_dir),
        "--n-mhe-scenarios",
        str(n_mhe),
    ]
    if smoke_dataloader:
        cmd.append("--smoke-dataloader")
    if verify_steady_branch_grad:
        cmd.append("--verify-steady-branch-grad")
    if production:
        cmd.append("--production")
    return cmd


def build_generate_command(
    config_path: Union[str, Path],
    campaign_id: str,
    view_id: str,
    *,
    physics_pool_dir: Union[str, Path] = DEFAULT_PHYSICS_POOL_DIR,
    workers: Optional[int] = None,
    production: bool = False,
    seal: bool = False,
    dry_run: bool = False,
    python_executable: Optional[str] = None,
    check_overwrite: bool = True,
) -> List[str]:
    """Build explicit ``shell=False`` CLI args for ``python -m data_generation generate``."""
    cfg = Path(config_path)
    if not cfg.is_file():
        raise FileNotFoundError(f"Phase-1 YAML config not found: {cfg}")

    cid = validate_safe_identifier(campaign_id, "campaign_id")
    vid = validate_safe_identifier(view_id, "view_id")

    if check_overwrite and not dry_run:
        assert_campaign_and_view_fresh(physics_pool_dir, cid, vid)

    n_workers = max(1, int(workers if workers is not None else detect_physical_cores()))
    py_exe = str(python_executable or default_python_executable())
    cmd: List[str] = [
        py_exe,
        "-m",
        "data_generation",
        "generate",
        "--config",
        str(cfg),
        "--campaign-id",
        cid,
        "--view-id",
        vid,
        "--physics-pool-dir",
        str(physics_pool_dir),
        "--workers",
        str(n_workers),
    ]
    if production:
        cmd.append("--production")
    if seal:
        cmd.append("--seal")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


# ---------------------------------------------------------------------------
# Non-Blocking Streaming Subprocess Job with Clean SIGTERM Cancel
# ---------------------------------------------------------------------------


class SubprocessJob:
    """Non-blocking ``shell=False`` subprocess wrapper with line-by-line streaming and ``SIGTERM`` cancel."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Union[str, Path] = REPO_ROOT,
        env: Optional[Mapping[str, str]] = None,
        label: str = "job",
        max_log_lines: int = 2000,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> None:
        if not cmd:
            raise ValueError("cmd must be a non-empty sequence of argument strings.")
        self.job_id: str = uuid.uuid4().hex[:10]
        self.label: str = str(label)
        self.cmd: List[str] = [str(part) for part in cmd]
        self.cwd: Path = Path(cwd)
        self._extra_env: Dict[str, str] = dict(env or {})
        self._max_log_lines: int = max(10, int(max_log_lines))
        self._on_line = on_line

        self._proc: Optional[subprocess.Popen[str]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._lines: Deque[str] = deque(maxlen=self._max_log_lines)
        self._total_lines_seen: int = 0
        self._read_cursor: int = 0

        self.started_at: Optional[float] = None
        self.ended_at: Optional[float] = None
        self._returncode: Optional[int] = None
        self._cancelled: bool = False

    def start(self) -> "SubprocessJob":
        """Spawn the child process with ``shell=False`` and begin streaming stdout/stderr."""
        with self._lock:
            if self._proc is not None:
                raise RuntimeError(f"SubprocessJob {self.job_id} has already been started.")

            merged_env = dict(os.environ)
            merged_env["PYTHONUNBUFFERED"] = "1"
            merged_env.update(self._extra_env)

            self.started_at = time.monotonic()
            self._proc = subprocess.Popen(
                self.cmd,
                cwd=str(self.cwd),
                env=merged_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
            )
            self._reader_thread = threading.Thread(
                target=self._drain_output,
                name=f"pipepool-job-{self.job_id}",
                daemon=True,
            )
            self._reader_thread.start()
        return self

    def _drain_output(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                line = raw_line.rstrip("\r\n")
                with self._lock:
                    self._lines.append(line)
                    self._total_lines_seen += 1
                if self._on_line is not None:
                    try:
                        self._on_line(line)
                    except Exception:
                        pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            rc = proc.wait()
            with self._lock:
                self._returncode = int(rc)
                if self.ended_at is None:
                    self.ended_at = time.monotonic()

    @property
    def pid(self) -> Optional[int]:
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def poll(self) -> Optional[int]:
        """Return process exit code if finished, or ``None`` if still running."""
        with self._lock:
            if self._proc is None:
                return None
            if self._returncode is not None:
                return self._returncode
            rc = self._proc.poll()
            if rc is not None:
                self._returncode = int(rc)
                if self.ended_at is None:
                    self.ended_at = time.monotonic()
            return self._returncode

    @property
    def returncode(self) -> Optional[int]:
        return self.poll()

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._proc is None:
                return False
            return self.poll() is None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def status(self) -> Literal["pending", "running", "succeeded", "failed", "cancelled"]:
        with self._lock:
            if self._proc is None:
                return "pending"
            rc = self.poll()
            if rc is None:
                return "running"
            if self._cancelled:
                return "cancelled"
            return "succeeded" if rc == 0 else "failed"

    @property
    def elapsed_s(self) -> float:
        with self._lock:
            if self.started_at is None:
                return 0.0
            end = self.ended_at if self.ended_at is not None else time.monotonic()
            return max(0.0, float(end - self.started_at))

    def get_logs(self, tail: Optional[int] = None) -> List[str]:
        """Return captured output lines (optionally limited to the most recent *tail* lines)."""
        with self._lock:
            lines = list(self._lines)
        if tail is not None and tail >= 0:
            return lines[-int(tail):] if tail > 0 else []
        return lines

    def get_log_text(self, tail: Optional[int] = None) -> str:
        """Return captured output lines joined with newlines."""
        return "\n".join(self.get_logs(tail=tail))

    def read_new_lines(self) -> List[str]:
        """Return only lines appended since the last :meth:`read_new_lines` call."""
        with self._lock:
            total = self._total_lines_seen
            available = len(self._lines)
            oldest_index = total - available
            start_cursor = max(self._read_cursor, oldest_index)
            offset = start_cursor - oldest_index
            new_lines = list(self._lines)[offset:]
            self._read_cursor = total
            return new_lines

    def wait(self, timeout: Optional[float] = None) -> int:
        """Wait for the subprocess and output reader thread to complete."""
        proc = self._proc
        if proc is None:
            raise RuntimeError(f"SubprocessJob {self.job_id} has not been started.")
        rc = proc.wait(timeout=timeout)
        thread = self._reader_thread
        if thread is not None:
            thread.join(timeout=timeout if timeout is not None else 5.0)
        with self._lock:
            self._returncode = int(rc)
            if self.ended_at is None:
                self.ended_at = time.monotonic()
            return self._returncode

    def cancel(self, grace_timeout_s: float = 5.0) -> Optional[int]:
        """Request clean termination via ``SIGTERM``, escalating to ``SIGKILL`` on timeout."""
        with self._lock:
            proc = self._proc
            if proc is None:
                self._cancelled = True
                return None
            self._cancelled = True
            if proc.poll() is not None:
                self._returncode = int(proc.returncode)
                if self.ended_at is None:
                    self.ended_at = time.monotonic()
                return self._returncode

        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass

        try:
            rc = proc.wait(timeout=max(0.1, float(grace_timeout_s)))
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            rc = proc.wait(timeout=5.0)

        thread = self._reader_thread
        if thread is not None:
            thread.join(timeout=2.0)

        with self._lock:
            self._returncode = int(rc)
            if self.ended_at is None:
                self.ended_at = time.monotonic()
            return self._returncode


def launch_job(
    cmd: Sequence[str],
    *,
    cwd: Union[str, Path] = REPO_ROOT,
    env: Optional[Mapping[str, str]] = None,
    label: str = "job",
    max_log_lines: int = 2000,
    on_line: Optional[Callable[[str], None]] = None,
) -> SubprocessJob:
    """Create and immediately start a :class:`SubprocessJob`."""
    return SubprocessJob(
        cmd,
        cwd=cwd,
        env=env,
        label=label,
        max_log_lines=max_log_lines,
        on_line=on_line,
    ).start()


__all__ = [
    "ImmutableArtifactError",
    "OverwriteGuardError",
    "SubprocessJob",
    "assert_campaign_and_view_fresh",
    "assert_projection_fresh",
    "build_audit_command",
    "build_generate_command",
    "build_prepare_ml_command",
    "default_python_executable",
    "detect_physical_cores",
    "is_view_sealed",
    "launch_job",
    "validate_safe_identifier",
]

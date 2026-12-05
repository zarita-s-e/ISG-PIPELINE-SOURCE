#!/usr/bin/env python3
"""Release Gate Verification Suite for PipeTwin-450 (v4.1 Public Release).

Author: Phd. PE. S. E. ZARITA

Implements the four release verification gates:
  - Gate R-1 (Zero-Leak Anonymization Scanner, exit code 2 on failure):
      Scans all git-tracked filenames, tracked text file contents, and internal
      keys/string metadata inside tracked .npz and .pkl artifacts against the
      forbidden identifier regex suite. Preserves Algerian Sahara geographic
      references and author attribution (`Phd. PE. S. E. ZARITA` / `ZARITA`),
      while blocking absolute workstation paths and all site/enterprise tokens.
  - Gate R-2 (Functional & Numerical Regression, skipped with --skip-tests):
      Runs the core headless pytest suites, `validate_repo.py --skip-pytest`,
      and numerical invariance checks (nominal half-cell steady linepack
      26,777.2 t +/- 0.5 t and B4 `policy="inlet"` reference calibration).
  - Gate R-3 (Repository Hygiene, GUI Exclusion & Artifact Size):
      Enforces <= 5 MiB per tracked file, clean git working tree under
      --strict, nbformat v4 + Python AST + output-path hygiene on all tracked
      .ipynb files, relative Markdown link resolution against tracked files,
      presence/hygiene of `data/scada_transient_317h.csv` and
      `data/elevation_profile.csv`, and strict exclusion of Desktop GUI files,
      GUI assets (`assets/`), and PyQt/PySide/GUI code or dependency imports.
  - Gate R-4 (Git History & Identity Audit, enabled with --check-git-history):
      Verifies single-commit squashed history (`git rev-list --count HEAD == 1`)
      OR zero Gate R-1 matches across commit messages, metadata, filenames, and
      `git log -p` diffs on the current branch, plus clean HEAD author/committer.

Exit codes:
  0  All executed gates passed.
  2  Gate R-1 (Zero-Leak Anonymization Scanner) failed.
  1  Any other gate (R-2, R-3, or R-4) failed while Gate R-1 passed.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import pickletools
import re
import subprocess
import sys
import time
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import urllib.parse
import zipfile

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

MAX_FILE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MiB

DEFAULT_EXEMPT_PATHS: frozenset[str] = frozenset(
    {
        "scripts/verify_release.py",
        "tests/test_release_gates.py",
    }
)

TEXT_SCAN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".yaml",
        ".yml",
        ".json",
        ".tex",
        ".bib",
        ".ipynb",
        ".sh",
        ".csv",
        ".toml",
        ".ini",
        ".txt",
        ".cfg",
    }
)

SCADA_REQUIRED_PATH: str = "data/scada_transient_317h.csv"
ELEVATION_REQUIRED_PATH: str = "data/elevation_profile.csv"

NOMINAL_LINEPACK_TONNES: float = 26777.2
NOMINAL_LINEPACK_TOL_TONNES: float = 0.5
B4_INLET_KC_RANGE: Tuple[float, float] = (0.83, 1.12)

R2_PYTEST_TARGETS: Tuple[str, ...] = (
    "tests/data_generation/",
    "tests/eda_studio/",
    "tests/test_engine_core.py",
    "tests/test_engine_plotting_and_utils.py",
    "tests/test_engine_pvt_and_cal.py",
    "tests/test_v4_spec_acceptance.py",
    "tests/test_benchmarks.py",
    "tests/test_release_gates.py",
)

# Gate R-3: Desktop GUI & GUI-asset exclusion rules.
# Blocks `GUI.py`, `GUI/`, `assets/`, Qt UI/resource assets, standalone/underscore
# `gui` path tokens (without falsely flagging `guide`), and PyQt/PySide/GUI imports.
GUI_FORBIDDEN_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("gui_root_path", re.compile(r"^GUI(?:\.py|/|$)", re.IGNORECASE)),
    ("assets_dir_path", re.compile(r"(?:^|/)assets(?:/|$)", re.IGNORECASE)),
    ("gui_path_token", re.compile(r"(?<![a-z])gui(?![a-z])|gui_|_gui(?![a-z])", re.IGNORECASE)),
    ("qt_asset_extension", re.compile(r"\.(?:ui|qrc)$", re.IGNORECASE)),
)

GUI_FORBIDDEN_CODE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("pyqt6_ref", re.compile(r"\bPyQt6\b", re.IGNORECASE)),
    ("pyqt5_ref", re.compile(r"\bPyQt5\b", re.IGNORECASE)),
    ("pyside_ref", re.compile(r"\bPySide(?:2|6)?\b", re.IGNORECASE)),
    ("from_gui_import", re.compile(r"\bfrom\s+GUI(?![a-zA-Z])", re.IGNORECASE)),
    ("import_gui", re.compile(r"\bimport\s+GUI(?![a-zA-Z])", re.IGNORECASE)),
)

# Forbidden token rules (case-insensitive).
# Alphanumeric boundaries `(?<![a-zA-Z0-9])` / `(?![a-zA-Z0-9])` match standard
# word boundaries AND snake_case identifier segments (e.g., `site_trip_pressure`).
# Explicitly NOT flagged: `Sahara`, `Saharan`, `Algeria`, `Algerian`, `ZARITA`.
LEAK_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    # Station / Field identifiers
    ("station_field", "kba", re.compile(r"(?<![a-zA-Z0-9])kba(?![a-zA-Z0-9])", re.IGNORECASE)),
    ("station_field", "hrm", re.compile(r"(?<![a-zA-Z0-9])hrm(?![a-zA-Z0-9])", re.IGNORECASE)),
    ("station_field", "krechba", re.compile(r"krechba", re.IGNORECASE)),
    ("station_field", "hassi", re.compile(r"hassi", re.IGNORECASE)),
    ("station_field", "rmel", re.compile(r"r['’]?mel", re.IGNORECASE)),
    ("station_field", "boumerdes", re.compile(r"boumerd[eè]s", re.IGNORECASE)),
    ("station_field", "tizi_ouzou", re.compile(r"tizi\s*ouzou", re.IGNORECASE)),
    # Enterprise / Operator identifiers
    ("enterprise", "isg", re.compile(r"(?<![a-zA-Z0-9])isg(?![a-zA-Z0-9])", re.IGNORECASE)),
    ("enterprise", "in_salah", re.compile(r"in[\s_-]*salah", re.IGNORECASE)),
    ("enterprise", "sonatrach", re.compile(r"sonatrach", re.IGNORECASE)),
    ("enterprise", "cndg", re.compile(r"(?<![a-zA-Z0-9])cndg(?![a-zA-Z0-9])", re.IGNORECASE)),
    ("enterprise", "gr3", re.compile(r"(?<![a-zA-Z0-9])gr3(?![a-zA-Z0-9])", re.IGNORECASE)),
    ("enterprise", "gmd", re.compile(r"(?<![a-zA-Z0-9])gmd(?![a-zA-Z0-9])", re.IGNORECASE)),
    # Workstation paths & legacy folder identifiers
    ("workstation_legacy", "linux_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+", re.IGNORECASE)),
    ("workstation_legacy", "windows_users_path", re.compile(r"C:(?:\\+|/)Users(?:\\+|/)", re.IGNORECASE)),
    ("workstation_legacy", "legacy_stable_folder", re.compile(r"STABLE\s+3-9-26", re.IGNORECASE)),
    ("workstation_legacy", "legacy_station_pair", re.compile(r"KBA[-_]?HRM", re.IGNORECASE)),
)

WORKSTATION_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("linux_home_path", re.compile(r"/home/[a-zA-Z0-9._-]+", re.IGNORECASE)),
    ("windows_users_path", re.compile(r"C:(?:\\+|/)Users(?:\\+|/)", re.IGNORECASE)),
)

CALENDAR_DATE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("iso_date_yyyy_mm_dd", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("slash_date_yyyy_mm_dd", re.compile(r"\b\d{4}/\d{2}/\d{2}\b")),
    ("slash_date_dd_mm_yyyy", re.compile(r"\b\d{2}/\d{2}/\d{4}\b")),
)

NBFORMAT_CELL_ID_RE = re.compile(r"^[a-zA-Z0-9-_]{1,64}$")
NON_PYTHON_CELL_MAGICS: frozenset[str] = frozenset(
    {
        "bash",
        "sh",
        "shell",
        "script",
        "writefile",
        "file",
        "html",
        "markdown",
        "md",
        "javascript",
        "js",
        "latex",
        "svg",
        "ruby",
        "perl",
        "cmd",
    }
)
SHELL_ASSIGN_RE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*!")
HELP_SYNTAX_RE = re.compile(r"^(\s*)[A-Za-z_][A-Za-z0-9_.]*\?{1,2}\s*$")

EXTERNAL_LINK_PREFIXES: Tuple[str, ...] = (
    "#",
    "http://",
    "https://",
    "mailto:",
    "file://",
    "conversation://",
    "ftp://",
    "data:",
)


# ==============================================================================
# Data Structures
# ==============================================================================


@dataclass(frozen=True)
class LeakViolation:
    """Single Gate R-1 anonymization leak finding."""

    file: str
    location: str
    category: str
    rule: str
    match: str
    snippet: str

    def format_line(self) -> str:
        return (
            f"{self.file}:{self.location} [{self.category}/{self.rule}] "
            f"matched {self.match!r} -> {self.snippet}"
        )


@dataclass
class GateResult:
    """Structured result for a single release verification gate."""

    gate_id: str
    name: str
    passed: bool
    summary: str
    details: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0


# ==============================================================================
# Shared Git & Environment Helpers
# ==============================================================================


def _run_git(
    repo_root: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    binary: bool = False,
) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=not binary,
        errors=None if binary else "replace",
        check=check,
    )


def get_tracked_files(repo_root: Path) -> List[str]:
    """Return sorted POSIX-style repo-relative paths of all git-tracked files."""
    proc = _run_git(repo_root, ["ls-files", "-z"], binary=True)
    raw = proc.stdout
    if not raw:
        return []
    entries = [part.decode("utf-8", errors="surrogateescape") for part in raw.split(b"\x00") if part]
    return sorted(entries)


def _resolve_python(repo_root: Path, python_exe: Optional[str] = None) -> str:
    if python_exe:
        return python_exe
    venv_py = repo_root / "venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _make_snippet(text: str, start: int, end: int, radius: int = 45) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    snippet = text[lo:hi].replace("\r", " ").replace("\n", " ").strip()
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(text):
        snippet = snippet + "..."
    return snippet


def _match_patterns_in_string(
    text: str,
    rel_path: str,
    location: str,
    patterns: Sequence[Tuple[str, str, re.Pattern[str]]] = LEAK_PATTERNS,
) -> List[LeakViolation]:
    violations: List[LeakViolation] = []
    for category, rule, regex in patterns:
        for m in regex.finditer(text):
            violations.append(
                LeakViolation(
                    file=rel_path,
                    location=location,
                    category=category,
                    rule=rule,
                    match=m.group(0),
                    snippet=_make_snippet(text, m.start(), m.end()),
                )
            )
    return violations


# ==============================================================================
# Gate R-1: Zero-Leak Anonymization Scanner
# ==============================================================================


def scan_filename_for_leaks(rel_path: str) -> List[LeakViolation]:
    """Scan a repo-relative filename/path for forbidden tokens."""
    return _match_patterns_in_string(rel_path, rel_path, "filename")


def scan_text_for_leaks(text: str, rel_path: str) -> List[LeakViolation]:
    """Scan text contents line-by-line, recording exact 1-based line numbers."""
    violations: List[LeakViolation] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        violations.extend(_match_patterns_in_string(line, rel_path, f"line {lineno}"))
    return violations


def _walk_python_object_strings(
    obj: Any,
    prefix: str,
    seen: Set[int],
    out: List[Tuple[str, str]],
    *,
    max_depth: int = 12,
) -> None:
    """Recursively collect `(object_path, string_value)` pairs from Python/NumPy objects."""
    if max_depth <= 0 or obj is None or isinstance(obj, (bool, int, float, complex)):
        return

    if isinstance(obj, str):
        out.append((prefix, obj))
        return

    if isinstance(obj, (bytes, bytearray)):
        try:
            decoded = bytes(obj).decode("utf-8")
        except UnicodeDecodeError:
            decoded = bytes(obj).decode("latin-1", errors="ignore")
        if decoded:
            out.append((prefix, decoded))
        return

    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)

    # NumPy array / scalar handling
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            if obj.dtype.kind in ("U", "S"):
                for idx, val in enumerate(obj.flat):
                    s = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
                    out.append((f"{prefix}[{idx}]", s))
            elif obj.dtype == object:
                for idx, val in enumerate(obj.flat):
                    _walk_python_object_strings(
                        val, f"{prefix}[{idx}]", seen, out, max_depth=max_depth - 1
                    )
            return
        if isinstance(obj, (np.str_, np.bytes_)):
            val = obj.item()
            _walk_python_object_strings(val, prefix, seen, out, max_depth=max_depth - 1)
            return
        if isinstance(obj, np.number):
            return
    except ImportError:
        pass

    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            if isinstance(k, (str, bytes, bytearray)):
                _walk_python_object_strings(
                    k, f"{prefix}.key({key_str})", seen, out, max_depth=max_depth - 1
                )
            _walk_python_object_strings(
                v, f"{prefix}[{key_str!r}]", seen, out, max_depth=max_depth - 1
            )
        return

    if isinstance(obj, (list, tuple, set, frozenset)):
        for idx, item in enumerate(obj):
            _walk_python_object_strings(
                item, f"{prefix}[{idx}]", seen, out, max_depth=max_depth - 1
            )
        return

    # Arbitrary object instance: check class metadata, __dict__, and __slots__
    cls = type(obj)
    cls_name = f"{cls.__module__}.{cls.__qualname__}"
    out.append((f"{prefix}.__class__", cls_name))

    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        for attr, val in obj_dict.items():
            out.append((f"{prefix}.attr", str(attr)))
            _walk_python_object_strings(
                val, f"{prefix}.{attr}", seen, out, max_depth=max_depth - 1
            )

    for base in cls.__mro__:
        slots = getattr(base, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            if hasattr(obj, slot):
                out.append((f"{prefix}.slot", str(slot)))
                _walk_python_object_strings(
                    getattr(obj, slot),
                    f"{prefix}.{slot}",
                    seen,
                    out,
                    max_depth=max_depth - 1,
                )


def scan_npz_for_leaks(path: Path, rel_path: str) -> List[LeakViolation]:
    """Scan internal keys, zip entry names, and string/object metadata inside an .npz file."""
    import numpy as np

    violations: List[LeakViolation] = []
    seen_entries: Set[str] = set()

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            for member in zf.namelist():
                seen_entries.add(member)
                violations.extend(
                    _match_patterns_in_string(member, rel_path, f"npz:member({member})")
                )

    with np.load(path, allow_pickle=True) as npz:
        for key in npz.files:
            if f"{key}.npy" not in seen_entries and key not in seen_entries:
                violations.extend(_match_patterns_in_string(key, rel_path, f"npz:key({key})"))
            arr = npz[key]
            extracted: List[Tuple[str, str]] = []
            _walk_python_object_strings(arr, f"npz:{key}", set(), extracted)
            for loc, text in extracted:
                violations.extend(_match_patterns_in_string(text, rel_path, loc))

    return violations


def scan_pkl_for_leaks(path: Path, rel_path: str) -> List[LeakViolation]:
    """Scan internal keys, class metadata, and string literals inside a .pkl / joblib file."""
    violations: List[LeakViolation] = []
    raw_bytes = path.read_bytes()
    seen_hits: Set[Tuple[str, str, str]] = set()

    # 1. Deserialize via joblib (fallback to pickle) and recursively walk object strings/keys
    loaded_obj: Any = None
    load_error: Optional[Exception] = None
    try:
        import joblib

        loaded_obj = joblib.load(path)
    except Exception as exc_joblib:
        try:
            loaded_obj = pickle.loads(raw_bytes)
        except Exception as exc_pkl:
            load_error = exc_pkl if raw_bytes else exc_joblib

    if loaded_obj is not None:
        extracted: List[Tuple[str, str]] = []
        _walk_python_object_strings(loaded_obj, "pkl:root", set(), extracted)
        for loc, text in extracted:
            for v in _match_patterns_in_string(text, rel_path, loc):
                sig = (v.rule, v.match.lower(), text)
                if sig not in seen_hits:
                    seen_hits.add(sig)
                    violations.append(v)

    # 2. Also scan leading pickle opcodes (catches raw strings even if deserialization failed)
    opcode_strings: List[Tuple[str, str]] = []
    try:
        for op_idx, (_op, arg, _pos) in enumerate(pickletools.genops(raw_bytes)):
            if isinstance(arg, str):
                opcode_strings.append((f"pkl:op[{op_idx}]", arg))
            elif isinstance(arg, bytes):
                try:
                    decoded = arg.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if decoded:
                    opcode_strings.append((f"pkl:op[{op_idx}]", decoded))
    except Exception:
        # joblib pickles embed raw NumPy array bytes after NumpyArrayWrapper headers;
        # step 1 above already walked the deserialized object.
        pass

    for loc, text in opcode_strings:
        for v in _match_patterns_in_string(text, rel_path, loc):
            sig = (v.rule, v.match.lower(), text)
            if sig not in seen_hits:
                seen_hits.add(sig)
                violations.append(v)

    if loaded_obj is None and load_error is not None and not opcode_strings:
        violations.append(
            LeakViolation(
                file=rel_path,
                location="pkl:load_error",
                category="binary_inspection",
                rule="unreadable_pkl",
                match=type(load_error).__name__,
                snippet=str(load_error)[:120],
            )
        )

    return violations


def _should_scan_text_file(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.suffix.lower() in TEXT_SCAN_EXTENSIONS:
        return True
    if p.name == "LICENSE":
        return True
    return False


def run_gate_r1(
    repo_root: Path,
    *,
    tracked_files: Optional[Sequence[str]] = None,
    exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
) -> Tuple[GateResult, List[LeakViolation]]:
    """Execute Gate R-1: Zero-Leak Anonymization Scanner across all tracked artifacts."""
    t0 = time.perf_counter()
    files = list(tracked_files) if tracked_files is not None else get_tracked_files(repo_root)
    exempt = set(exempt_paths)

    violations: List[LeakViolation] = []
    scanned_text = 0
    scanned_binary = 0

    for rel in files:
        violations.extend(scan_filename_for_leaks(rel))
        if rel in exempt:
            continue

        abs_path = repo_root / rel
        if not abs_path.is_file():
            continue

        suffix = abs_path.suffix.lower()
        if _should_scan_text_file(rel):
            scanned_text += 1
            text = abs_path.read_text(encoding="utf-8", errors="replace")
            violations.extend(scan_text_for_leaks(text, rel))
        elif suffix == ".npz":
            scanned_binary += 1
            violations.extend(scan_npz_for_leaks(abs_path, rel))
        elif suffix == ".pkl":
            scanned_binary += 1
            violations.extend(scan_pkl_for_leaks(abs_path, rel))

    elapsed = time.perf_counter() - t0
    passed = len(violations) == 0
    details = [v.format_line() for v in violations]
    summary = (
        f"0 leaks across {len(files)} tracked filenames, "
        f"{scanned_text} text files, {scanned_binary} binary (.npz/.pkl) artifacts"
        if passed
        else f"{len(violations)} leak violation(s) found across {len({v.file for v in violations})} file(s)"
    )
    return (
        GateResult(
            gate_id="R-1",
            name="Zero-Leak Anonymization Scanner",
            passed=passed,
            summary=summary,
            details=details,
            elapsed_s=elapsed,
        ),
        violations,
    )


# ==============================================================================
# Gate R-2: Functional & Numerical Regression
# ==============================================================================


_NUMERICAL_INVARIANCE_SCRIPT = r"""
import contextlib
import io
import json
from pathlib import Path
import sys
import numpy as np

repo_root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo_root))

from engine.data_structures import DataFilesConfig, FluidConfig, OperatingConditions, PipelineConfig
from engine.friction import create_friction_factor_function
from engine.properties import create_property_functions_from_npz, load_elevation_profile, temperature_profile
from engine.steady_state import solve_steady_state
from engine.transient_kernels import compute_node_volumes
from data_generation.runner import run_b4_calibration_reference

cfg = json.loads((repo_root / "configs" / "simulation_config.json").read_text(encoding="utf-8"))
pipe = PipelineConfig(
    length=450085.0,
    diameter=float(cfg["diameter"]),
    roughness=float(cfg["roughness"]),
    elevation_change=0.0,
    n_nodes=int(cfg["n_nodes"]),
)
fluid = FluidConfig(name=str(cfg["fluid_name"]))
df = DataFilesConfig(
    pvt_lookup_file=str(repo_root / cfg["pvt_file"]),
    elevation_file=str(repo_root / cfg["elevation_file"]),
)
op = OperatingConditions(
    mass_flow=113.3,
    p_inlet=float(cfg["p_inlet"]),
    p_outlet=float(cfg["p_outlet"]),
    T_inlet=float(cfg["T_inlet"]),
    T_outlet=float(cfg["T_outlet"]),
)
with contextlib.redirect_stdout(io.StringIO()):
    pipe.dz_array = load_elevation_profile(df, pipe)
    rho_fn, _, visc_fn = create_property_functions_from_npz(df, fluid)
    fluid.viscosity_func = visc_fn
    fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
    p_prof = solve_steady_state(pipe, fluid, op, rho_fn, fric_fn, fixed_mass_flow=False)

x_nodes = np.linspace(0.0, pipe.length, pipe.n_nodes)
T_prof = temperature_profile(x_nodes, 0.0, pipe.length, op.T_inlet, op.T_outlet)
rho_prof = np.asarray(rho_fn(p_prof, T_prof), dtype=float)
V_nodes = compute_node_volumes(pipe, endpoint_half_volume=True)
linepack_tonnes = float(np.sum(rho_prof * V_nodes)) / 1000.0

with contextlib.redirect_stdout(io.StringIO()):
    b4 = run_b4_calibration_reference(use_cache=False)

payload = {
    "steady_mass_flow_kg_s": float(op.mass_flow),
    "steady_pressures_finite": bool(np.all(np.isfinite(p_prof))),
    "linepack_tonnes": linepack_tonnes,
    "b4": {
        "capacitance_policy": b4.get("capacitance_policy"),
        "k_c_engine_inlet": float(b4.get("k_c_engine_inlet", float("nan"))),
        "eps_drift_inlet_kg_s": float(b4.get("eps_drift_inlet_kg_s", float("nan"))),
        "mean_station_rmse_inlet_bar": float(b4.get("mean_station_rmse_inlet_bar", float("nan"))),
        "k_c_inlet_in_valid_range": bool(b4.get("k_c_inlet_in_valid_range", False)),
        "converged": bool(b4.get("converged", False)),
    },
}
print("INVARIANCE_JSON:" + json.dumps(payload))
"""


def check_numerical_invariance(
    repo_root: Path,
    *,
    python_exe: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Verify nominal half-cell steady linepack (26,777.2 +/- 0.5 t) and B4 inlet policy."""
    py = _resolve_python(repo_root, python_exe)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    proc = subprocess.run(
        [py, "-c", _NUMERICAL_INVARIANCE_SCRIPT, str(repo_root)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        return False, [f"Numerical invariance subprocess failed (exit {proc.returncode}): {msg}"]

    marker = "INVARIANCE_JSON:"
    payload: Optional[Dict[str, Any]] = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            payload = json.loads(line[len(marker) :])
            break

    if payload is None:
        return False, ["Numerical invariance script produced no INVARIANCE_JSON output"]

    errors: List[str] = []
    lp_t = float(payload["linepack_tonnes"])
    ss_flow = float(payload["steady_mass_flow_kg_s"])
    if not payload.get("steady_pressures_finite", False) or ss_flow <= 0.0:
        errors.append(f"Invalid steady-state solution: mass_flow={ss_flow}")
    if abs(lp_t - NOMINAL_LINEPACK_TONNES) > NOMINAL_LINEPACK_TOL_TONNES:
        errors.append(
            f"Nominal half-cell steady linepack={lp_t:.3f} t outside "
            f"{NOMINAL_LINEPACK_TONNES:.1f} +/- {NOMINAL_LINEPACK_TOL_TONNES:.1f} t"
        )

    b4 = payload.get("b4", {})
    kc_inlet = float(b4.get("k_c_engine_inlet", float("nan")))
    rmse_inlet = float(b4.get("mean_station_rmse_inlet_bar", float("nan")))
    lo_kc, hi_kc = B4_INLET_KC_RANGE
    if b4.get("capacitance_policy") != "inlet":
        errors.append(f"B4 reference capacitance_policy={b4.get('capacitance_policy')!r} != 'inlet'")
    if not b4.get("converged", False):
        errors.append(f"B4 policy='inlet' reference did not converge (rmse={rmse_inlet:.4f} bar)")
    if not b4.get("k_c_inlet_in_valid_range", False) or not (lo_kc <= kc_inlet <= hi_kc):
        errors.append(
            f"B4 k_c_engine_inlet={kc_inlet:.4f} outside valid range [{lo_kc}, {hi_kc}]"
        )

    if errors:
        return False, errors

    return True, [
        f"Nominal half-cell steady linepack={lp_t:.2f} t (target {NOMINAL_LINEPACK_TONNES:.1f} +/- "
        f"{NOMINAL_LINEPACK_TOL_TONNES:.1f} t, m_dot={ss_flow:.2f} kg/s)",
        f"B4 policy='inlet' OK: k_c_inlet={kc_inlet:.4f} (in [{lo_kc}, {hi_kc}]), "
        f"RMSE={rmse_inlet:.4f} bar",
    ]


def run_gate_r2(
    repo_root: Path,
    *,
    python_exe: Optional[str] = None,
    skip_tests: bool = False,
) -> GateResult:
    """Execute Gate R-2: Headless pytest suites, validate_repo.py, and numerical invariance."""
    t0 = time.perf_counter()
    if skip_tests:
        return GateResult(
            gate_id="R-2",
            name="Functional & Numerical Regression",
            passed=True,
            summary="SKIPPED (--skip-tests)",
            details=["Skipped pytest, validate_repo.py --skip-pytest, and numerical invariance"],
            elapsed_s=time.perf_counter() - t0,
        )

    py = _resolve_python(repo_root, python_exe)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    details: List[str] = []
    failures: List[str] = []

    # 1. Core headless pytest suite
    missing_targets = [t for t in R2_PYTEST_TARGETS if not (repo_root / t).exists()]
    if missing_targets:
        failures.append(f"Missing required pytest target(s): {missing_targets}")
    else:
        proc_pytest = subprocess.run(
            [py, "-m", "pytest", "-q", *R2_PYTEST_TARGETS],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc_pytest.returncode != 0:
            tail = "\n".join((proc_pytest.stdout + "\n" + proc_pytest.stderr).strip().splitlines()[-30:])
            failures.append(f"pytest failed (exit {proc_pytest.returncode}):\n{tail}")
        else:
            last_line = next(
                (ln.strip() for ln in reversed(proc_pytest.stdout.splitlines()) if ln.strip()),
                "pytest passed",
            )
            details.append(f"pytest: {last_line}")

    # 2. validate_repo.py --skip-pytest
    validate_script = repo_root / "validate_repo.py"
    if not validate_script.is_file():
        failures.append("Missing validate_repo.py")
    else:
        proc_val = subprocess.run(
            [py, str(validate_script), "--skip-pytest"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc_val.returncode != 0:
            tail = "\n".join((proc_val.stdout + "\n" + proc_val.stderr).strip().splitlines()[-25:])
            failures.append(f"validate_repo.py --skip-pytest failed (exit {proc_val.returncode}):\n{tail}")
        else:
            details.append("validate_repo.py --skip-pytest: PASS")

    # 3. Numerical invariance (steady half-cell linepack + B4 inlet policy)
    inv_ok, inv_msgs = check_numerical_invariance(repo_root, python_exe=py)
    if inv_ok:
        details.extend(inv_msgs)
    else:
        failures.extend(inv_msgs)

    elapsed = time.perf_counter() - t0
    passed = len(failures) == 0
    return GateResult(
        gate_id="R-2",
        name="Functional & Numerical Regression",
        passed=passed,
        summary="All R-2 checks passed" if passed else f"{len(failures)} R-2 check(s) failed",
        details=details + failures,
        elapsed_s=elapsed,
    )


# ==============================================================================
# Gate R-3: Repository Hygiene & Artifact Size
# ==============================================================================


def check_artifact_sizes(
    repo_root: Path,
    tracked_files: Sequence[str],
    *,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> List[str]:
    """Return list of failure strings for any tracked file exceeding `max_bytes` (default 5 MiB)."""
    issues: List[str] = []
    for rel in tracked_files:
        p = repo_root / rel
        if not p.is_file():
            issues.append(f"Tracked file missing on disk: {rel}")
            continue
        size = p.stat().st_size
        if size > max_bytes:
            mib = size / (1024.0 * 1024.0)
            limit_mib = max_bytes / (1024.0 * 1024.0)
            issues.append(f"Oversized tracked file ({mib:.2f} MiB > {limit_mib:.2f} MiB): {rel}")
    return issues


def check_working_tree_clean(repo_root: Path) -> Tuple[bool, List[str]]:
    """Check `git status --porcelain` is completely empty."""
    proc = _run_git(repo_root, ["status", "--porcelain"])
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return len(lines) == 0, lines


def strip_ipython_magics(src: str) -> Optional[str]:
    """Strip IPython cell/line magics and shell escapes while preserving line numbers & indentation.

    Returns ``None`` when the cell starts with a non-Python cell magic such as
    ``%%bash`` or ``%%writefile``.
    """
    lines = src.splitlines(keepends=True)
    if not lines:
        return ""

    # Detect cell magic on the first non-empty line
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%%"):
            magic_name = stripped[2:].split()[0].lower() if len(stripped) > 2 else ""
            if magic_name in NON_PYTHON_CELL_MAGICS:
                return None
            # Python-body cell magic (e.g., %%time, %%capture): neutralize header line only
            lines[idx] = "# stripped cell magic\n"
        break

    cleaned: List[str] = []
    for line in lines:
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        ending = "\n" if line.endswith("\n") else ""

        if stripped.startswith(("%", "!")):
            cleaned.append(f"{indent}pass  # stripped magic{ending}")
            continue

        m_assign = SHELL_ASSIGN_RE.match(line)
        if m_assign:
            cleaned.append(f"{m_assign.group(1)}{m_assign.group(2)} = None  # stripped shell{ending}")
            continue

        m_help = HELP_SYNTAX_RE.match(line)
        if m_help:
            cleaned.append(f"{m_help.group(1)}pass  # stripped help{ending}")
            continue

        cleaned.append(line)

    return "".join(cleaned)


def _validate_nbformat_v4_schema(nb: Any, rel_path: str) -> List[str]:
    """Pure-Python nbformat v4 structural validator matching nbformat.validate()."""
    errors: List[str] = []
    if not isinstance(nb, dict):
        return [f"{rel_path}: notebook root JSON must be an object"]

    nb_ver = nb.get("nbformat")
    nb_minor = nb.get("nbformat_minor")
    if isinstance(nb_ver, bool) or nb_ver != 4:
        errors.append(f"{rel_path}: expected nbformat == 4, got {nb_ver!r}")
    if isinstance(nb_minor, bool) or not isinstance(nb_minor, int) or nb_minor < 0:
        errors.append(f"{rel_path}: invalid nbformat_minor {nb_minor!r}")
    if not isinstance(nb.get("metadata"), dict):
        errors.append(f"{rel_path}: top-level 'metadata' must be a dict")

    cells = nb.get("cells")
    if not isinstance(cells, list):
        errors.append(f"{rel_path}: top-level 'cells' must be a list")
        return errors

    valid_output_types = {"stream", "display_data", "execute_result", "error"}
    seen_ids: Set[str] = set()

    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            errors.append(f"{rel_path}: cell[{idx}] must be a dict")
            continue
        ctype = cell.get("cell_type")
        if ctype not in ("code", "markdown", "raw"):
            errors.append(f"{rel_path}: cell[{idx}] invalid cell_type {ctype!r}")
        if not isinstance(cell.get("metadata"), dict):
            errors.append(f"{rel_path}: cell[{idx}] missing dict 'metadata'")
        src = cell.get("source")
        if not (isinstance(src, str) or (isinstance(src, list) and all(isinstance(s, str) for s in src))):
            errors.append(f"{rel_path}: cell[{idx}] 'source' must be str or list[str]")

        if "id" in cell:
            cid = cell["id"]
            if not isinstance(cid, str) or not NBFORMAT_CELL_ID_RE.match(cid):
                errors.append(f"{rel_path}: cell[{idx}] invalid cell id {cid!r}")
            elif cid in seen_ids:
                errors.append(f"{rel_path}: cell[{idx}] duplicate cell id {cid!r}")
            else:
                seen_ids.add(cid)

        if ctype == "code":
            outputs = cell.get("outputs")
            if not isinstance(outputs, list):
                errors.append(f"{rel_path}: code cell[{idx}] must define list 'outputs'")
            else:
                for out_idx, out_item in enumerate(outputs):
                    if not isinstance(out_item, dict):
                        errors.append(f"{rel_path}: cell[{idx}].outputs[{out_idx}] must be a dict")
                    elif out_item.get("output_type") not in valid_output_types:
                        errors.append(
                            f"{rel_path}: cell[{idx}].outputs[{out_idx}] invalid output_type "
                            f"{out_item.get('output_type')!r}"
                        )
            ec = cell.get("execution_count", "__missing__")
            if ec == "__missing__" or (ec is not None and (isinstance(ec, bool) or not isinstance(ec, int))):
                errors.append(f"{rel_path}: code cell[{idx}] invalid 'execution_count': {ec!r}")

    return errors


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)


def validate_notebook_file(path: Path, rel_path: str) -> List[str]:
    """Validate a single .ipynb for nbformat v4 compliance, code AST, and clean cell outputs."""
    errors: List[str] = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{rel_path}: invalid JSON ({exc})"]

    # 1. Pure-Python nbformat v4 schema validation
    schema_errors = _validate_nbformat_v4_schema(nb, rel_path)
    errors.extend(schema_errors)

    # 2. Official nbformat.validate() whenever nbformat is installed
    if not schema_errors and importlib.util.find_spec("nbformat") is not None:
        nbformat_mod = importlib.import_module("nbformat")
        try:
            nb_node = nbformat_mod.from_dict(nb)
            nbformat_mod.validate(nb_node)
        except Exception as exc:
            first_line = str(exc).splitlines()[0] if str(exc) else repr(exc)
            errors.append(f"{rel_path}: nbformat.validate() failed: {first_line}")

    cells = nb.get("cells")
    if not isinstance(cells, list):
        return errors

    # 3. Python AST parse on every code cell + workstation-path scan on every cell output
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        cid = cell.get("id") or f"cell[{idx}]"
        raw_src = cell.get("source", "")
        src_text = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)

        cleaned = strip_ipython_magics(src_text)
        if cleaned is not None:
            try:
                ast.parse(cleaned, filename=f"{rel_path}::{cid}")
            except SyntaxError as exc:
                errors.append(
                    f"{rel_path}::{cid} line {exc.lineno}: Python SyntaxError: {exc.msg}"
                )

        outputs = cell.get("outputs", [])
        if isinstance(outputs, list):
            for out_idx, out_item in enumerate(outputs):
                for text_val in _iter_strings(out_item):
                    for rule, pat in WORKSTATION_PATH_PATTERNS:
                        m = pat.search(text_val)
                        if m:
                            snippet = _make_snippet(text_val, m.start(), m.end())
                            errors.append(
                                f"{rel_path}::{cid}.outputs[{out_idx}] [{rule}] "
                                f"leaked workstation path {m.group(0)!r} -> {snippet}"
                            )
                            break

    return errors


def check_notebooks(repo_root: Path, tracked_files: Sequence[str]) -> List[str]:
    """Validate all git-tracked .ipynb notebooks."""
    issues: List[str] = []
    for rel in tracked_files:
        if not rel.lower().endswith(".ipynb"):
            continue
        p = repo_root / rel
        if not p.is_file():
            issues.append(f"Tracked notebook missing on disk: {rel}")
            continue
        issues.extend(validate_notebook_file(p, rel))
    return issues


def _select_markdown_doc_files(tracked_files: Sequence[str]) -> List[str]:
    selected: List[str] = []
    for rel in tracked_files:
        if rel in ("README.md", "AGENTS.md", "archive/README.md", "kaggle/README.md"):
            selected.append(rel)
        elif rel.endswith(".md") and (rel.startswith("docs/") or rel.startswith("specs/")):
            selected.append(rel)
    return sorted(selected)


def _strip_markdown_fences(text: str) -> str:
    """Remove fenced code blocks (``` or ~~~) from Markdown text."""
    out_lines: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if not in_fence:
            m = re.match(r"^(`{3,}|~{3,})", stripped)
            if m:
                in_fence = True
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                continue
            out_lines.append(line)
        else:
            if re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped):
                in_fence = False
    return "".join(out_lines)


def _extract_markdown_target(raw_inside_parens: str) -> str:
    raw = raw_inside_parens.strip()
    if not raw:
        return ""
    if raw.startswith("<") and ">" in raw:
        return raw[1 : raw.index(">")].strip()
    # Strip optional title: `path/to/file.md "title"` or `'title'`
    m_title = re.match(r'^(.+?)\s+(?:"[^"]*"|\'[^\']*\')\s*$', raw)
    if m_title:
        return m_title.group(1).strip()
    return raw


def check_markdown_links(
    repo_root: Path,
    tracked_files: Sequence[str],
) -> Tuple[int, int, List[str]]:
    """Verify every relative Markdown link in curated docs resolves to an existing tracked file."""
    tracked_set: Set[str] = set(tracked_files)
    tracked_dirs: Set[str] = set()
    for rel in tracked_files:
        parent = Path(rel).parent
        while str(parent) not in ("", "."):
            tracked_dirs.add(parent.as_posix())
            parent = parent.parent

    md_files = _select_markdown_doc_files(tracked_files)
    broken: List[str] = []

    for req_root in ("README.md", "AGENTS.md"):
        if req_root not in tracked_set:
            broken.append(f"Required root documentation file is not tracked: {req_root}")

    inline_code_re = re.compile(r"`[^`\n]+`")
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\n]+)\)")

    repo_resolved = repo_root.resolve()
    total_links = 0

    for rel_md in md_files:
        md_path = repo_root / rel_md
        if not md_path.is_file():
            broken.append(f"Tracked Markdown file missing on disk: {rel_md}")
            continue
        text = md_path.read_text(encoding="utf-8", errors="replace")
        cleaned = inline_code_re.sub("", _strip_markdown_fences(text))

        for match in link_re.finditer(cleaned):
            raw_target = _extract_markdown_target(match.group(1))
            if not raw_target or raw_target.startswith(EXTERNAL_LINK_PREFIXES):
                continue
            clean_target = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean_target:
                continue
            clean_target = urllib.parse.unquote(clean_target)
            total_links += 1

            resolved = (md_path.parent / clean_target).resolve()
            try:
                rel_target = resolved.relative_to(repo_resolved).as_posix()
            except ValueError:
                broken.append(f"{rel_md} -> {raw_target} (escapes repository root)")
                continue

            if rel_target == ".":
                continue

            is_tracked_file = rel_target in tracked_set and resolved.is_file()
            is_tracked_dir = rel_target in tracked_dirs and resolved.is_dir()
            if not (is_tracked_file or is_tracked_dir):
                broken.append(f"{rel_md} -> {raw_target} (target {rel_target!r} not tracked/missing)")

    return len(md_files), total_links, broken


def check_required_data_files(
    repo_root: Path,
    tracked_files: Sequence[str],
    *,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> List[str]:
    """Verify required anonymized SCADA & elevation CSVs are tracked, clean, and within limits."""
    tracked_set = set(tracked_files)
    issues: List[str] = []

    for req_rel in (SCADA_REQUIRED_PATH, ELEVATION_REQUIRED_PATH):
        p = repo_root / req_rel
        if req_rel not in tracked_set:
            issues.append(f"Required data file is not git-tracked: {req_rel}")
        if not p.is_file():
            issues.append(f"Required data file missing on disk: {req_rel}")
            continue
        size = p.stat().st_size
        if size == 0:
            issues.append(f"Required data file is empty: {req_rel}")
        if size > max_bytes:
            issues.append(
                f"Required data file exceeds {max_bytes / (1024 * 1024):.1f} MiB: "
                f"{req_rel} ({size / (1024 * 1024):.2f} MiB)"
            )

    scada_path = repo_root / SCADA_REQUIRED_PATH
    if scada_path.is_file():
        text = scada_path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule, pat in CALENDAR_DATE_PATTERNS:
                m = pat.search(line)
                if m:
                    issues.append(
                        f"{SCADA_REQUIRED_PATH}:line {lineno} [{rule}] calendar timestamp "
                        f"found: {m.group(0)!r}"
                    )
                    break
        leak_hits = scan_text_for_leaks(text, SCADA_REQUIRED_PATH)
        for v in leak_hits:
            issues.append(f"SCADA leak: {v.format_line()}")

    return issues


def _should_scan_gui_code_file(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.suffix.lower() == ".py":
        return True
    if p.name in ("requirements.txt", "pyproject.toml"):
        return True
    return False


def check_gui_exclusions(
    repo_root: Path,
    tracked_files: Sequence[str],
    *,
    exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
) -> List[str]:
    """Verify no Desktop GUI files, GUI assets, or PyQt/PySide/GUI code references exist."""
    exempt = set(exempt_paths)
    issues: List[str] = []

    for rel in tracked_files:
        for rule, pat in GUI_FORBIDDEN_PATH_PATTERNS:
            m = pat.search(rel)
            if m:
                issues.append(
                    f"Forbidden GUI/asset tracked path [{rule}]: {rel} (matched {m.group(0)!r})"
                )
                break

        if rel in exempt or not _should_scan_gui_code_file(rel):
            continue

        abs_path = repo_root / rel
        if not abs_path.is_file():
            continue

        text = abs_path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule, pat in GUI_FORBIDDEN_CODE_PATTERNS:
                m = pat.search(line)
                if m:
                    snippet = _make_snippet(line, m.start(), m.end())
                    issues.append(
                        f"{rel}:line {lineno} [gui_exclusion/{rule}] "
                        f"matched {m.group(0)!r} -> {snippet}"
                    )
                    break

    return issues


def run_gate_r3(
    repo_root: Path,
    *,
    tracked_files: Optional[Sequence[str]] = None,
    strict: bool = False,
    exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
) -> GateResult:
    """Execute Gate R-3: Artifact size, working tree, notebooks, links, SCADA data, & GUI exclusion."""
    t0 = time.perf_counter()
    files = list(tracked_files) if tracked_files is not None else get_tracked_files(repo_root)

    failures: List[str] = []
    notes: List[str] = []

    # 1. File size <= 5 MiB
    size_issues = check_artifact_sizes(repo_root, files)
    if size_issues:
        failures.extend(size_issues)
    else:
        notes.append(f"Artifact sizes OK ({len(files)} tracked files all <= 5.00 MiB)")

    # 2. Clean working tree (enforced when --strict)
    is_clean, dirty_lines = check_working_tree_clean(repo_root)
    if strict and not is_clean:
        preview = ", ".join(dirty_lines[:10])
        suffix = f" (+{len(dirty_lines) - 10} more)" if len(dirty_lines) > 10 else ""
        failures.append(f"Working tree is dirty under --strict ({len(dirty_lines)} entry/entries): {preview}{suffix}")
    elif is_clean:
        notes.append("Working tree clean")
    else:
        notes.append(f"Working tree has {len(dirty_lines)} uncommitted change(s) (non-strict mode)")

    # 3. Notebooks validation
    nb_count = sum(1 for f in files if f.lower().endswith(".ipynb"))
    nb_issues = check_notebooks(repo_root, files)
    if nb_issues:
        failures.extend(nb_issues)
    else:
        notes.append(f"Notebooks OK ({nb_count} tracked .ipynb validated)")

    # 4. Relative Markdown links
    n_md, n_links, broken_links = check_markdown_links(repo_root, files)
    if broken_links:
        failures.extend(broken_links)
    else:
        notes.append(f"Markdown links OK ({n_links} links across {n_md} tracked docs)")

    # 5. Required anonymized SCADA & elevation CSV files
    data_issues = check_required_data_files(repo_root, files)
    if data_issues:
        failures.extend(data_issues)
    else:
        notes.append(
            f"Required data files OK ({SCADA_REQUIRED_PATH} & {ELEVATION_REQUIRED_PATH} tracked, "
            "0 calendar dates, 0 leaks)"
        )

    # 6. Desktop GUI & GUI-asset exclusion check
    gui_issues = check_gui_exclusions(repo_root, files, exempt_paths=exempt_paths)
    if gui_issues:
        failures.extend(gui_issues)
    else:
        notes.append(
            f"GUI & asset exclusion OK ({len(files)} tracked paths & code/dependency files clean)"
        )

    elapsed = time.perf_counter() - t0
    passed = len(failures) == 0
    return GateResult(
        gate_id="R-3",
        name="Repository Hygiene & Artifact Size",
        passed=passed,
        summary="All R-3 hygiene checks passed" if passed else f"{len(failures)} R-3 violation(s) found",
        details=notes + failures,
        elapsed_s=elapsed,
    )


# ==============================================================================
# Gate R-4: Git History & Identity Audit (--check-git-history)
# ==============================================================================


def run_gate_r4(
    repo_root: Path,
    *,
    exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
    max_diff_violations: int = 50,
) -> GateResult:
    """Execute Gate R-4: Verify clean git history and HEAD author/committer identity."""
    t0 = time.perf_counter()
    exempt = set(exempt_paths)
    failures: List[str] = []
    notes: List[str] = []

    # 1. Commit count on current HEAD
    count_proc = _run_git(repo_root, ["rev-list", "--count", "HEAD"], check=False)
    if count_proc.returncode != 0:
        return GateResult(
            gate_id="R-4",
            name="Git History & Identity Audit",
            passed=False,
            summary="Failed to inspect git HEAD",
            details=[count_proc.stderr.strip() or "git rev-list --count HEAD failed"],
            elapsed_s=time.perf_counter() - t0,
        )
    commit_count = int(count_proc.stdout.strip())

    # 2. Check HEAD author/committer info and HEAD commit message
    head_meta = _run_git(
        repo_root,
        ["log", "-1", "--format=%an%x1f%ae%x1f%cn%x1f%ce%x1f%B"],
    ).stdout
    parts = head_meta.split("\x1f", 4)
    if len(parts) < 5:
        failures.append("Unable to parse HEAD author/committer metadata")
    else:
        an, ae, cn, ce, head_msg = (p.strip() for p in parts)
        for label, val in (
            ("HEAD author_name", an),
            ("HEAD author_email", ae),
            ("HEAD committer_name", cn),
            ("HEAD committer_email", ce),
        ):
            if not val:
                failures.append(f"Empty git identity field: {label}")
            else:
                for v in _match_patterns_in_string(val, "<git-head>", label):
                    failures.append(v.format_line())
        for v in scan_text_for_leaks(head_msg, "<git-head-message>"):
            failures.append(v.format_line())
        notes.append(f"HEAD identity: author={an} <{ae}>, committer={cn} <{ce}>")

    # 3. Single squashed commit vs multi-commit history scan
    if commit_count == 1:
        notes.append("Single squashed root commit on HEAD (git rev-list --count HEAD == 1)")
    else:
        notes.append(f"Scanning {commit_count} commits in branch history for Gate R-1 leaks")

        # 3a. Scan all commit messages & identities across branch history
        log_proc = _run_git(
            repo_root,
            ["log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e"],
        )
        for record in log_proc.stdout.split("\x1e"):
            record = record.strip("\r\n")
            if not record:
                continue
            fields = record.split("\x1f", 5)
            if len(fields) < 6:
                continue
            sha, an, ae, cn, ce, msg = fields
            short_sha = sha[:10]
            for fld_name, fld_val in (
                ("author_name", an),
                ("author_email", ae),
                ("committer_name", cn),
                ("committer_email", ce),
                ("commit_message", msg),
            ):
                for v in _match_patterns_in_string(fld_val, f"commit:{short_sha}", fld_name):
                    failures.append(v.format_line())

        # 3b. Scan git log -p diffs & historical paths (exempting release-gate regex definitions)
        diff_proc = _run_git(
            repo_root,
            ["-c", "core.quotePath=false", "log", "-p", "--no-color", "--format=COMMIT_SHA:%H"],
        )
        current_sha = "unknown"
        current_file = ""
        diff_hits = 0
        truncated = False

        for raw_line in diff_proc.stdout.splitlines():
            if raw_line.startswith("COMMIT_SHA:"):
                current_sha = raw_line[len("COMMIT_SHA:") :][:10]
                current_file = ""
                continue
            if raw_line.startswith("diff --git "):
                # Parse `diff --git a/<path> b/<path>` (with optional quotes around spaces)
                m_diff = re.match(r'^diff --git "?a/(.+?)"? "?b/(.+?)"?$', raw_line)
                if m_diff:
                    a_path, b_path = m_diff.group(1), m_diff.group(2)
                    current_file = b_path
                    for path_candidate in {a_path, b_path}:
                        for v in _match_patterns_in_string(
                            path_candidate, f"commit:{current_sha}", "diff_filename"
                        ):
                            failures.append(v.format_line())
                            diff_hits += 1
                continue

            if current_file in exempt:
                continue

            # Check added/removed/context diff content lines
            if raw_line.startswith(("+", "-")) and not raw_line.startswith(("+++", "---")):
                hits = _match_patterns_in_string(
                    raw_line[1:], f"commit:{current_sha}:{current_file}", "diff"
                )
                for v in hits:
                    failures.append(v.format_line())
                    diff_hits += 1
                    if diff_hits >= max_diff_violations:
                        truncated = True
                        break
            if truncated:
                break

        if truncated:
            failures.append(
                f"History diff scan truncated at {max_diff_violations} violations; "
                "squash onto an orphan public release branch before publishing."
            )

    elapsed = time.perf_counter() - t0
    passed = len(failures) == 0
    summary = (
        f"Git history & HEAD identity clean ({commit_count} commit(s))"
        if passed
        else f"Git history audit failed ({len(failures)} issue(s) across {commit_count} commit(s))"
    )
    return GateResult(
        gate_id="R-4",
        name="Git History & Identity Audit",
        passed=passed,
        summary=summary,
        details=notes + failures,
        elapsed_s=elapsed,
    )


# ==============================================================================
# CLI Runner & Reporting
# ==============================================================================


def _print_report(results: Sequence[GateResult], *, max_details_per_gate: int = 80) -> None:
    print("=" * 76)
    print(" PIPETWIN-450 RELEASE VERIFICATION GATE REPORT")
    print("=" * 76)
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] Gate {res.gate_id} ({res.name}) [{res.elapsed_s:.2f}s]")
        print(f"       {res.summary}")
        shown = res.details[:max_details_per_gate]
        for line in shown:
            print(f"         - {line}")
        if len(res.details) > max_details_per_gate:
            rem = len(res.details) - max_details_per_gate
            print(f"         ... (+{rem} more detail lines)")
    print("=" * 76)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PipeTwin-450 v4.1 Release Verification Suite (Gates R-1 through R-4)."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict release mode (clean working tree + full Gate R-1/R-2/R-3 checks).",
    )
    parser.add_argument(
        "--check-git-history",
        action="store_true",
        help="Run Gate R-4 git commit history and HEAD identity audit.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip Gate R-2 (pytest, validate_repo.py, numerical invariance) for fast R-1/R-3 dry runs.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory to audit (default: parent of scripts/).",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write a structured JSON gate report.",
    )
    args = parser.parse_args(argv)

    if args.strict and args.skip_tests:
        parser.error("--skip-tests cannot be combined with --strict")

    repo_root = args.repo_root.resolve()
    tracked_files = get_tracked_files(repo_root)

    r1_res, _violations = run_gate_r1(repo_root, tracked_files=tracked_files)
    r2_res = run_gate_r2(repo_root, skip_tests=args.skip_tests)
    r3_res = run_gate_r3(repo_root, tracked_files=tracked_files, strict=args.strict)

    results: List[GateResult] = [r1_res, r2_res, r3_res]
    if args.check_git_history:
        results.append(run_gate_r4(repo_root))

    _print_report(results)

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "repo_root": str(repo_root),
            "strict": bool(args.strict),
            "check_git_history": bool(args.check_git_history),
            "skip_tests": bool(args.skip_tests),
            "gates": [
                {
                    "gate_id": r.gate_id,
                    "name": r.name,
                    "passed": r.passed,
                    "summary": r.summary,
                    "elapsed_s": round(r.elapsed_s, 4),
                    "details": r.details,
                }
                for r in results
            ],
        }
        args.json_report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not r1_res.passed:
        print("RESULT: FAILED (Gate R-1 zero-leak violation -> exit 2)")
        return 2
    if any(not r.passed for r in results):
        failed_ids = ", ".join(r.gate_id for r in results if not r.passed)
        print(f"RESULT: FAILED (Gate(s) {failed_ids} failed -> exit 1)")
        return 1

    print("RESULT: ALL EXECUTED RELEASE GATES PASSED (exit 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

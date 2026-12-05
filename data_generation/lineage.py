"""
Cryptographic Lineage, Content-Addressed Asset Locking, and Dataset Card Builder.

Conforms to SPEC-DG-V4.1 Pillar A (DNV-RP-0497 / DNV-RP-0513 / ISO/IEC 5259-2:2024):
- Content-addressed ``assets_lock/`` snapshots (``<prefix>_<sha256_8>.<ext>``) for the
  four canonical upstream engine inputs:
    1. ``gerg2008_pvt_50x50_<sha8>.npz``
    2. ``temperature_shape_model_<sha8>.pkl``
    3. ``elevation_profile_<sha8>.csv``
    4. ``engine_vv_report_<sha8>.json``
- Git commit SHA (``git rev-parse HEAD``) and strict clean-tree gate for ``--production``.
- Exact runtime package inventory (``python``, ``numpy``, ``scipy``, ``numba``,
  ``CoolProp``, ``pyarrow``, ``torch``).
- Dual Benchmark-4 calibration reference recording (``k_c_engine_split`` vs.
  ``k_c_engine_inlet``).
- ``dataset_card.json`` generation and integrity verification.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

DATASET_CARD_SCHEMA_ID: str = "sml-dataset-card-v4.1"
ASSURANCE_STANDARDS: List[str] = [
    "DNV-RP-A204",
    "DNV-RP-0497",
    "DNV-RP-0513",
    "DNV-RP-0665",
    "ISO/IEC 5259-2:2024",
    "ASME V&V 20-2009",
]

REQUIRED_PACKAGES: Tuple[str, ...] = (
    "python",
    "numpy",
    "scipy",
    "numba",
    "CoolProp",
    "pyarrow",
    "torch",
)

# Canonical mapping: asset_key -> (default_repo_relpath, locked_filename_prefix)
DEFAULT_ENGINE_ASSETS: Dict[str, Tuple[str, str]] = {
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

B4_INLET_KC_BOUNDS: Tuple[float, float] = (0.83, 1.12)


class DirtyRepositoryError(RuntimeError):
    """Raised when ``--production`` runs against an uncommitted git working tree."""


class AssetIntegrityError(RuntimeError):
    """Raised when a content-addressed ``assets_lock/`` file fails SHA-256 verification."""


def compute_sha256(path: Union[str, Path]) -> str:
    """Compute the full lowercase hexadecimal SHA-256 digest of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_lineage(
    repo_root: Union[str, Path] = REPO_ROOT,
    require_clean: bool = False,
) -> Dict[str, Any]:
    """
    Collect git commit SHA and working-tree cleanliness status.

    Parameters
    ----------
    repo_root : path-like
        Repository directory where git commands execute.
    require_clean : bool, default False
        When True (``--production`` mode), raise ``DirtyRepositoryError`` if
        ``git status --porcelain`` is non-empty or if HEAD cannot be resolved.
    """
    root = Path(repo_root)

    def _run_git(args: List[str]) -> Tuple[int, str, str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
        except FileNotFoundError as exc:
            return 127, "", str(exc)

    rc_sha, sha_out, sha_err = _run_git(["rev-parse", "HEAD"])
    git_sha = sha_out if rc_sha == 0 and sha_out else "unknown"

    rc_branch, branch_out, _ = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    git_branch = branch_out if rc_branch == 0 and branch_out else "unknown"

    rc_status, status_out, status_err = _run_git(["status", "--porcelain"])
    if rc_status == 0:
        porcelain_lines = [ln for ln in status_out.splitlines() if ln.strip()]
        git_dirty = len(porcelain_lines) > 0
    else:
        porcelain_lines = [f"git_status_error: {status_err or sha_err}"]
        git_dirty = True

    lineage = {
        "git_sha": git_sha,
        "git_branch": git_branch,
        "git_dirty": bool(git_dirty),
        "dirty_file_count": int(len(porcelain_lines)) if rc_status == 0 else -1,
        "git_status_porcelain": porcelain_lines[:200],
        "git_status_truncated": len(porcelain_lines) > 200,
    }

    if require_clean and (git_dirty or git_sha == "unknown"):
        sample = "; ".join(porcelain_lines[:5])
        raise DirtyRepositoryError(
            "Production lineage gate failed: git working tree is dirty or git HEAD "
            f"could not be resolved (git_sha={git_sha!r}, dirty_count={len(porcelain_lines)}, "
            f"sample=[{sample}]). Commit or stash changes before running with --production."
        )

    return lineage


def get_package_versions(
    packages: Tuple[str, ...] = REQUIRED_PACKAGES,
) -> Dict[str, str]:
    """
    Collect exact version strings for Python and required scientific/ML packages.

    Uses ``importlib.metadata.version`` first so querying heavy packages such as
    ``torch`` remains instantaneous (<50 ms) without forcing module import.
    """
    versions: Dict[str, str] = {}
    for pkg in packages:
        if pkg == "python":
            versions["python"] = platform.python_version()
            continue

        ver: Optional[str] = None
        for dist_name in (pkg, pkg.lower()):
            try:
                ver = importlib.metadata.version(dist_name)
                break
            except importlib.metadata.PackageNotFoundError:
                continue

        if ver is None:
            try:
                mod = importlib.import_module(pkg)
                ver = str(getattr(mod, "__version__", "unknown"))
            except Exception:
                ver = "not_installed"

        versions[pkg] = ver
    return versions


def _safe_relpath(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def lock_engine_assets(
    physics_pool_dir: Union[str, Path],
    repo_root: Union[str, Path] = REPO_ROOT,
    asset_overrides: Optional[Dict[str, Union[str, Path]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Copy and cryptographically verify the 4 canonical engine assets into
    ``<physics_pool_dir>/assets_lock/<prefix>_<sha256_8>.<ext>``.

    Idempotent: if a content-addressed file already exists (including inside a
    read-only sealed pool), its SHA-256 digest is verified rather than overwritten.
    """
    pool_dir = Path(physics_pool_dir)
    root = Path(repo_root)
    lock_dir = pool_dir / "assets_lock"
    lock_dir.mkdir(parents=True, exist_ok=True)
    overrides = asset_overrides or {}

    locked: Dict[str, Dict[str, Any]] = {}
    for asset_key, (default_relpath, prefix) in DEFAULT_ENGINE_ASSETS.items():
        if asset_key in overrides and overrides[asset_key] is not None:
            src_path = Path(overrides[asset_key])
            if not src_path.is_absolute():
                src_path = root / src_path
        else:
            src_path = root / default_relpath

        if not src_path.is_file():
            raise FileNotFoundError(
                f"Required engine asset '{asset_key}' not found at {src_path}"
            )

        sha256_hex = compute_sha256(src_path)
        sha8 = sha256_hex[:8]
        ext = src_path.suffix.lower()
        locked_filename = f"{prefix}_{sha8}{ext}"
        dest_path = lock_dir / locked_filename

        if dest_path.exists():
            existing_sha = compute_sha256(dest_path)
            if existing_sha != sha256_hex:
                raise AssetIntegrityError(
                    f"Existing locked asset '{dest_path}' has SHA-256 {existing_sha}, "
                    f"expected {sha256_hex} (prefix collision or corruption)."
                )
        else:
            shutil.copy2(src_path, dest_path)
            copied_sha = compute_sha256(dest_path)
            if copied_sha != sha256_hex:
                raise AssetIntegrityError(
                    f"Post-copy SHA-256 verification failed for '{dest_path}': "
                    f"got {copied_sha}, expected {sha256_hex}."
                )

        locked[asset_key] = {
            "asset_key": asset_key,
            "source_relpath": _safe_relpath(src_path, root),
            "locked_filename": locked_filename,
            "locked_relpath": f"assets_lock/{locked_filename}",
            "sha256": sha256_hex,
            "sha256_8": sha8,
            "size_bytes": int(dest_path.stat().st_size),
        }

    return locked


def verify_assets_lock(
    physics_pool_dir: Union[str, Path],
    expected_assets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify integrity and completeness of ``<physics_pool_dir>/assets_lock/``.

    Checks:
    1. All 4 canonical engine asset keys are present.
    2. Each locked file exists on disk and is non-empty.
    3. Recomputed SHA-256 matches both the ``_<sha8>`` filename tag and any
       expected full 64-character SHA-256 digest recorded in ``dataset_card.json``.
    """
    pool_dir = Path(physics_pool_dir)
    lock_dir = pool_dir / "assets_lock"
    errors: List[str] = []
    verified: Dict[str, Dict[str, Any]] = {}

    if not lock_dir.is_dir():
        return {
            "passed": False,
            "assets_lock_dir": str(lock_dir),
            "verified_assets": {},
            "errors": [f"Missing assets_lock directory: {lock_dir}"],
        }

    for asset_key, (_, prefix) in DEFAULT_ENGINE_ASSETS.items():
        if expected_assets is not None:
            entry = expected_assets.get(asset_key)
            if not isinstance(entry, dict) and asset_key == "engine_vv_report":
                for k_alt, v_alt in expected_assets.items():
                    if k_alt.startswith("engine_") and k_alt.endswith("_vv_report") and isinstance(v_alt, dict):
                        entry = v_alt
                        break
            if not isinstance(entry, dict):
                errors.append(f"dataset_card missing assets_lock entry for '{asset_key}'")
                continue
            rel = entry.get("locked_relpath") or f"assets_lock/{entry.get('locked_filename', '')}"
            target_path = pool_dir / rel
            expected_sha = str(entry.get("sha256", "")).lower().strip()
        else:
            matches = sorted(lock_dir.glob(f"{prefix}_*"))
            if not matches and asset_key == "engine_vv_report":
                matches = sorted(lock_dir.glob("engine_*_vv_report_*.json"))
            if not matches:
                errors.append(f"No locked asset file found matching '{prefix}_*' in {lock_dir}")
                continue
            target_path = matches[-1]
            expected_sha = ""

        if not target_path.is_file():
            errors.append(f"Locked asset file missing on disk: {target_path}")
            continue

        actual_sha = compute_sha256(target_path)
        actual_sha8 = actual_sha[:8]
        stem = target_path.stem
        expected_suffix = f"_{actual_sha8}"
        if not stem.endswith(expected_suffix):
            errors.append(
                f"Filename hash mismatch for '{target_path.name}': "
                f"recomputed sha256[:8]={actual_sha8}"
            )
            continue

        if expected_sha and actual_sha != expected_sha:
            errors.append(
                f"SHA-256 digest mismatch for '{asset_key}' ({target_path.name}): "
                f"disk={actual_sha}, expected={expected_sha}"
            )
            continue

        verified[asset_key] = {
            "locked_filename": target_path.name,
            "locked_relpath": f"assets_lock/{target_path.name}",
            "sha256": actual_sha,
            "sha256_8": actual_sha8,
            "size_bytes": int(target_path.stat().st_size),
            "verified": True,
        }

    return {
        "passed": len(errors) == 0 and len(verified) == len(DEFAULT_ENGINE_ASSETS),
        "assets_lock_dir": str(lock_dir),
        "verified_assets": verified,
        "errors": errors,
    }


def read_vv_report_b4_reference(
    vv_report_path: Optional[Union[str, Path]] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Extract canonical Benchmark-4 legacy ``split`` calibration reference and
    Benchmark-1 ``M_nom_tonnes`` from ``benchmarks/engine_vv_report.json``.
    """
    path = (
        Path(vv_report_path)
        if vv_report_path is not None
        else Path(repo_root) / DEFAULT_ENGINE_ASSETS["engine_vv_report"][0]
    )
    if not path.is_file():
        raise FileNotFoundError(f"Engine V&V report not found: {path}")

    report = json.loads(path.read_text(encoding="utf-8"))
    b4_cal = (
        report.get("benchmark_4_scada_hindcast", {})
        .get("calibration", {})
        .get("pde_calibrated", {})
    )
    b1_half = report.get("benchmark_1_grid_convergence", {}).get("half_cell", [])
    m_nom_n40 = None
    for row in b1_half:
        if int(row.get("n_nodes", -1)) == 40:
            m_nom_n40 = float(row["M0_tonnes"])
            break

    return {
        "k_c_engine_split": float(b4_cal.get("k_c_engine", 0.9217401351247732)),
        "k_c_ols_split": float(b4_cal.get("k_c_ols", 1.0849044778381416)),
        "eps_drift_split_kg_s": float(b4_cal.get("eps_drift_kg_s", 1.6044149544574624)),
        "alpha_eps_ref": float(b4_cal.get("alpha_eps", 1.0001371817822222)),
        "drift_policy_ref": str(b4_cal.get("drift_policy", "split")),
        "m_nom_tonnes_n40": m_nom_n40 if m_nom_n40 is not None else 26777.2,
        "vv_report_sha256": compute_sha256(path),
        "vv_overall_gates_passed": bool(report.get("overall_gates_passed", False)),
    }


def _normalize_b4_reference(
    b4_reference: Optional[Dict[str, Any]],
    repo_root: Path,
) -> Dict[str, Any]:
    """Normalize B4 reference payload so both ``split`` and ``inlet`` k_c values are recorded."""
    vv_ref = read_vv_report_b4_reference(repo_root=repo_root)
    merged: Dict[str, Any] = dict(vv_ref)
    if b4_reference:
        merged.update(b4_reference)

    # Support alternate key spellings from caller modules cleanly
    if "k_c_engine_split" not in merged:
        if "k_c_split" in merged:
            merged["k_c_engine_split"] = float(merged["k_c_split"])
        else:
            merged["k_c_engine_split"] = vv_ref["k_c_engine_split"]

    if "k_c_engine_inlet" not in merged:
        for alt in ("k_c_inlet", "k_c_engine", "inlet_k_c"):
            if alt in merged and merged[alt] is not None:
                merged["k_c_engine_inlet"] = float(merged[alt])
                break

    kc_inlet = merged.get("k_c_engine_inlet")
    if kc_inlet is not None:
        kc_inlet_f = float(kc_inlet)
        merged["k_c_engine_inlet"] = kc_inlet_f
        lo, hi = B4_INLET_KC_BOUNDS
        merged["inlet_kc_bounds"] = [lo, hi]
        merged["inlet_kc_in_bounds"] = bool(lo <= kc_inlet_f <= hi)
    else:
        merged["inlet_kc_bounds"] = list(B4_INLET_KC_BOUNDS)
        merged["inlet_kc_in_bounds"] = False

    merged["k_c_engine_split"] = float(merged["k_c_engine_split"])
    return merged


def build_dataset_card(
    campaign_id: str,
    view_id: str,
    physics_pool_dir: Union[str, Path],
    assets_lock: Optional[Dict[str, Dict[str, Any]]] = None,
    b4_reference: Optional[Dict[str, Any]] = None,
    git_lineage: Optional[Dict[str, Any]] = None,
    package_versions: Optional[Dict[str, str]] = None,
    production_mode: bool = False,
    physics_contract: Optional[Dict[str, Any]] = None,
    campaign_summary: Optional[Dict[str, Any]] = None,
    qa_summary: Optional[Dict[str, Any]] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Assemble the cryptographic ``dataset_card.json`` payload (DNV-RP-0497 / 0513).

    When ``production_mode=True``, enforces a clean git tree unless a pre-validated
    clean ``git_lineage`` dict is supplied.
    """
    root = Path(repo_root)
    pool_dir = Path(physics_pool_dir)

    git_info = (
        dict(git_lineage)
        if git_lineage is not None
        else get_git_lineage(repo_root=root, require_clean=production_mode)
    )
    if production_mode and (git_info.get("git_dirty", True) or git_info.get("git_sha") == "unknown"):
        raise DirtyRepositoryError(
            "Production dataset_card requires a clean git working tree with a valid HEAD SHA."
        )

    pkgs = dict(package_versions) if package_versions is not None else get_package_versions()
    locked_assets = (
        dict(assets_lock)
        if assets_lock is not None
        else lock_engine_assets(pool_dir, repo_root=root)
    )
    b4_norm = _normalize_b4_reference(b4_reference, repo_root=root)

    default_contract = {
        "schema_id": "sml-pool-traj-v4",
        "n_nodes": 40,
        "n_segments": 39,
        "total_duration_h": 240.0,
        "steady_prefix_h": 48.0,
        "base_cadence_s": 900,
        "n_knots": 961,
        "quadrature": "gauss_legendre_16pt",
        "capacitance_policy": "inlet",
        "thermal_mode": "pchip_instant",
        "m_nom_tonnes": 26777.2,
        "recovery_ratio": 0.95,
        "eps_drift_phase1_kg_s": 0.0,
    }
    if physics_contract:
        default_contract.update(physics_contract)

    return {
        "schema_id": DATASET_CARD_SCHEMA_ID,
        "spec_version": "SPEC-DG-V4.1",
        "standards": list(ASSURANCE_STANDARDS),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_id": str(campaign_id),
        "view_id": str(view_id),
        "production_mode": bool(production_mode),
        "git": git_info,
        "packages": pkgs,
        "assets_lock": locked_assets,
        "b4_calibration_reference": b4_norm,
        "physics_contract": default_contract,
        "campaign_summary": dict(campaign_summary or {}),
        "qa_summary": dict(qa_summary or {}),
    }


def write_dataset_card(
    card: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """Serialize ``dataset_card.json`` with deterministic formatting."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out


def load_dataset_card(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and parse an existing ``dataset_card.json``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"dataset_card.json not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))

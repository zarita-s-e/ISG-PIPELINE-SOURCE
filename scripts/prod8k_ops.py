#!/usr/bin/env python3
"""Operational helpers for SPEC-OPS-8K-V1.0 & SPEC-KAGGLE-TRAIN-V1.0 local 8k pipeline.

Provides modular, unit-testable routines invoked by ``scripts/run_prod_8k_local.sh``:
1. ``emit_scaling_views`` (``emit-views``): Emit declarative zero-duplication union
   scaling views ``pool-v4.1-prod-{2k,4k,8k}.json`` under ``<physics_pool_dir>/views/``,
   handling idempotent re-runs when ``views/`` is already sealed read-only.
2. ``locate_locked_pvt_asset`` (``locate-pvt``): Locate and cryptographically verify
   ``assets_lock/gerg2008_pvt_50x50_<sha8>.npz``.
3. ``export_kaggle_dataset`` (``export-kaggle-dataset``): Assemble private Kaggle
   Dataset staging directories ``dist_kaggle/prod8k_scada/`` and
   ``dist_kaggle/prod8k_clean/`` containing the Phase-2 projection directory,
   locked PVT ``.npz``, ``prod8k_handoff_manifest.json``, ``sha256sums.txt``,
   and ``dataset-metadata.json``.
4. ``emit_handoff_manifest`` (``emit-handoff-manifest``) & ``write_sha256sums``:
   Backwards-compatible helpers for legacy uncompressed ``.tar`` handoff manifests.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_generation.lineage import (
    DEFAULT_ENGINE_ASSETS,
    compute_sha256,
    get_git_lineage,
    load_dataset_card,
)
from data_generation.pool_io import load_pool_registry, write_view

HANDOFF_MANIFEST_SCHEMA_VERSION: str = "sml-prod8k-handoff-v1.0"
OPS_SPEC_ID: str = "SPEC-OPS-8K-V1.0"
KAGGLE_SPEC_ID: str = "SPEC-KAGGLE-TRAIN-V1.0"

KAGGLE_PROJECTION_REQUIRED_FILES: Tuple[str, ...] = (
    "normalization.json",
    "modal_basis.npz",
    "prepare_card.json",
    "qa_report.json",
)

DEFAULT_CAMPAIGN_PREFIX: str = "cmp_202612_prod8k"
DEFAULT_OOD_PACKS: Tuple[str, ...] = (
    "ood_v4_0_amplitude",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)
SCALING_VIEW_SPECS: Tuple[Tuple[str, str, Tuple[int, ...]], ...] = (
    ("pool-v4.1-prod-2k", "2k", (0,)),
    ("pool-v4.1-prod-4k", "4k", (0, 1)),
    ("pool-v4.1-prod-8k", "8k", (0, 1, 2, 3)),
)
BASELINE_NAMES: Tuple[str, ...] = (
    "persistence",
    "causal_steady_weymouth",
    "damped_linear_extrap",
)


def _is_dir_readonly(path: Path) -> bool:
    if not path.exists():
        return False
    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    return (path.stat().st_mode & write_mask) == 0 or not os.access(path, os.W_OK)


def locate_locked_pvt_asset(physics_pool_dir: Union[str, Path]) -> Dict[str, Any]:
    """Locate and verify ``assets_lock/gerg2008_pvt_50x50_<sha8>.npz``."""
    pool_dir = Path(physics_pool_dir)
    lock_dir = pool_dir / "assets_lock"
    _, prefix = DEFAULT_ENGINE_ASSETS["pvt_table"]

    if not lock_dir.is_dir():
        raise FileNotFoundError(f"Missing assets_lock directory: {lock_dir}")

    matches = sorted(lock_dir.glob(f"{prefix}_*.npz"))
    if not matches:
        raise FileNotFoundError(
            f"No locked PVT table matching '{prefix}_*.npz' found in {lock_dir}"
        )

    # Prefer the asset registered in pool_registry.json when present
    target: Optional[Path] = None
    reg = load_pool_registry(pool_dir)
    reg_pvt = reg.get("assets_lock", {}).get("pvt_table", {})
    if isinstance(reg_pvt, Mapping) and reg_pvt.get("locked_filename"):
        cand = lock_dir / str(reg_pvt["locked_filename"])
        if cand.is_file():
            target = cand
    if target is None:
        target = matches[-1]

    sha256 = compute_sha256(target)
    sha8 = sha256[:8]
    if not target.stem.endswith(f"_{sha8}"):
        raise RuntimeError(
            f"Locked PVT filename digest mismatch for '{target.name}': "
            f"actual sha256[:8]={sha8}"
        )

    return {
        "path": str(target.resolve()),
        "filename": target.name,
        "sha256": sha256,
        "sha256_8": sha8,
        "size_bytes": int(target.stat().st_size),
    }


def emit_scaling_views(
    physics_pool_dir: Union[str, Path],
    *,
    campaign_prefix: str = DEFAULT_CAMPAIGN_PREFIX,
    ood_packs: Sequence[str] = DEFAULT_OOD_PACKS,
    production_mode: bool = True,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """Emit declarative union scaling views ``pool-v4.1-prod-{2k,4k,8k}.json``.

    Idempotent when ``<physics_pool_dir>/views/`` is already sealed read-only:
    verifies all three view JSONs match the expected campaign and OOD pack lists
    instead of failing on write permissions.
    """
    pool_dir = Path(physics_pool_dir)
    ood_list = [str(p) for p in ood_packs]
    all_campaigns = [f"{campaign_prefix}_b{i}" for i in range(4)]

    # Verify required campaign and OOD artifacts exist on disk
    for cid in all_campaigns:
        cdir = pool_dir / "campaigns" / cid
        if not (cdir / "manifest.parquet").is_file():
            raise FileNotFoundError(f"Missing campaign manifest: {cdir / 'manifest.parquet'}")
        if not (cdir / "dataset_card.json").is_file():
            raise FileNotFoundError(f"Missing campaign dataset_card.json: {cdir / 'dataset_card.json'}")

    for pname in ood_list:
        odir = pool_dir / "ood_packs" / pname
        if not (odir / "manifest.parquet").is_file():
            raise FileNotFoundError(f"Missing OOD pack manifest: {odir / 'manifest.parquet'}")

    # Resolve lineage metadata from Block 0 dataset_card + assets_lock
    b0_card = load_dataset_card(pool_dir / "campaigns" / all_campaigns[0] / "dataset_card.json")
    engine_git_sha = str(
        b0_card.get("git", {}).get("git_sha")
        or get_git_lineage(repo_root=repo_root, require_clean=False).get("git_sha", "unknown")
    )
    pvt_info = locate_locked_pvt_asset(pool_dir)
    pvt_sha256 = pvt_info["sha256"]

    views_dir = pool_dir / "views"
    already_sealed = _is_dir_readonly(views_dir)

    emitted: Dict[str, str] = {}
    if already_sealed:
        for view_id, _tier, block_indices in SCALING_VIEW_SPECS:
            expected_campaigns = [f"{campaign_prefix}_b{i}" for i in block_indices]
            vpath = views_dir / f"{view_id}.json"
            if not vpath.is_file():
                raise RuntimeError(
                    f"views/ directory is sealed read-only but required view is missing: {vpath}"
                )
            doc = json.loads(vpath.read_text(encoding="utf-8"))
            if doc.get("view_id") != view_id or doc.get("campaigns") != expected_campaigns or doc.get("ood_packs") != ood_list:
                raise RuntimeError(
                    f"Sealed view {vpath} does not match expected SPEC-OPS-8K-V1.0 layout "
                    f"(got campaigns={doc.get('campaigns')}, ood_packs={doc.get('ood_packs')})"
                )
            emitted[view_id] = str(vpath)
        return {
            "already_sealed": True,
            "views": emitted,
            "engine_git_sha": engine_git_sha,
            "pvt_sha256": pvt_sha256,
        }

    for view_id, tier, block_indices in SCALING_VIEW_SPECS:
        campaigns = [f"{campaign_prefix}_b{i}" for i in block_indices]
        vpath = write_view(
            pool_dir,
            view_id,
            campaigns=campaigns,
            ood_packs=ood_list,
            metadata={
                "spec_version": "SPEC-DG-V4.1",
                "ops_spec_id": OPS_SPEC_ID,
                "scaling_tier": tier,
                "n_blocks": len(campaigns),
                "production_mode": bool(production_mode),
                "engine_git_sha": engine_git_sha,
                "pvt_sha256": pvt_sha256,
            },
        )
        emitted[view_id] = str(vpath)

    return {
        "already_sealed": False,
        "views": emitted,
        "engine_git_sha": engine_git_sha,
        "pvt_sha256": pvt_sha256,
    }


def extract_gate_c4_rmse_table(qa_report: Mapping[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Extract a compact split x baseline RMSE summary table from ``qa_report.json``."""
    scorecard = (
        qa_report.get("pillars", {})
        .get("pillar_c", {})
        .get("gate_c4_causal_baselines", {})
        .get("scorecard", {})
    )
    splits_map = scorecard.get("splits", {})
    table: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for split_name in sorted(splits_map.keys()):
        sp_entry = splits_map[split_name] or {}
        baselines_map = sp_entry.get("baselines", {}) or {}
        split_out: Dict[str, Dict[str, Any]] = {}

        ordered_names = list(BASELINE_NAMES) + [
            b for b in sorted(baselines_map.keys()) if b not in BASELINE_NAMES
        ]
        for bname in ordered_names:
            if bname not in baselines_map:
                continue
            b_entry = baselines_map[bname] or {}
            overall = b_entry.get("overall", {}) or {}

            def _opt_rmse(cls_key: str) -> Optional[float]:
                cls_d = b_entry.get(cls_key)
                if not isinstance(cls_d, Mapping) or int(cls_d.get("n_windows", 0)) <= 0:
                    return None
                val = cls_d.get("rmse_bar")
                return float(val) if val is not None else None

            split_out[bname] = {
                "overall_rmse_bar": (
                    float(overall["rmse_bar"]) if overall.get("rmse_bar") is not None else None
                ),
                "steady_state_rmse_bar": _opt_rmse("steady_state"),
                "mild_transient_rmse_bar": _opt_rmse("mild_transient"),
                "heavy_transient_rmse_bar": _opt_rmse("heavy_transient"),
                "overall_mae_bar": (
                    float(overall["mae_bar"]) if overall.get("mae_bar") is not None else None
                ),
                "overall_p95_bar": (
                    float(overall["p95_bar"]) if overall.get("p95_bar") is not None else None
                ),
                "n_windows": int(overall.get("n_windows", 0)),
            }

        table[str(split_name)] = split_out

    return table


def _summarize_projection_handoff(
    *,
    projections_dir: Path,
    dist_colab_dir: Path,
    view_id: str,
    projection_tag: str,
    tar_filename: str,
    require_qa_pass: bool = True,
) -> Dict[str, Any]:
    proj_dir_name = f"{view_id}__{projection_tag}"
    proj_dir = projections_dir / proj_dir_name
    norm_path = proj_dir / "normalization.json"
    qa_path = proj_dir / "qa_report.json"
    card_path = proj_dir / "prepare_card.json"
    tar_path = dist_colab_dir / tar_filename

    for req_label, req_path in (
        ("prepare_card.json", card_path),
        ("normalization.json", norm_path),
        ("qa_report.json", qa_path),
        ("tarball", tar_path),
    ):
        if not req_path.is_file():
            raise FileNotFoundError(
                f"Projection '{projection_tag}' missing {req_label}: {req_path}"
            )

    prepare_card = json.loads(card_path.read_text(encoding="utf-8"))
    qa_report = json.loads(qa_path.read_text(encoding="utf-8"))

    qa_passed = bool(qa_report.get("overall_passed", False))
    qa_exit_code = int(qa_report.get("exit_code", 2))
    failed_gates = [str(g) for g in (qa_report.get("failed_gates") or [])]
    iso_metrics = qa_report.get("iso_5259_2_metrics") or []
    qa_gates_total = int(len(iso_metrics))
    qa_gates_passed = int(sum(1 for m in iso_metrics if bool(m.get("passed", False))))

    if require_qa_pass and (not qa_passed or qa_exit_code != 0):
        raise RuntimeError(
            f"Refusing to emit Colab handoff manifest: QA audit failed for '{projection_tag}' "
            f"(overall_passed={qa_passed}, exit_code={qa_exit_code}, failed_gates={failed_gates})."
        )

    counts = prepare_card.get("counts", {}) or {}
    return {
        "projection_tag": str(projection_tag),
        "projection_dir_name": proj_dir_name,
        "tar_filename": str(tar_filename),
        "tar_sha256": compute_sha256(tar_path),
        "tar_size_bytes": int(tar_path.stat().st_size),
        "normalization_sha256": compute_sha256(norm_path),
        "qa_report_sha256": compute_sha256(qa_path),
        "qa_passed": qa_passed,
        "qa_exit_code": qa_exit_code,
        "qa_gates_passed": qa_gates_passed,
        "qa_gates_total": qa_gates_total,
        "failed_gates": failed_gates,
        "splits": list(prepare_card.get("splits") or []),
        "n_windows_by_split": dict(counts.get("n_windows_by_split") or {}),
        "gate_c4_baseline_rmse": extract_gate_c4_rmse_table(qa_report),
    }


def emit_handoff_manifest(
    *,
    physics_pool_dir: Union[str, Path],
    projections_dir: Union[str, Path],
    dist_colab_dir: Union[str, Path],
    view_id: str = "pool-v4.1-prod-8k",
    tag_scada: str = "proj_1h_lh13_lf168_modal_scada",
    tag_clean: str = "proj_1h_lh13_lf168_modal_clean",
    tar_scada: str = "pipetwin_v4_1_prod8k_modal_scada.tar",
    tar_clean: str = "pipetwin_v4_1_prod8k_modal_clean.tar",
    repo_root: Union[str, Path] = REPO_ROOT,
    require_qa_pass: bool = True,
) -> Dict[str, Any]:
    """Build and write ``dist_colab/prod8k_handoff_manifest.json``."""
    pool_dir = Path(physics_pool_dir)
    proj_root = Path(projections_dir)
    dist_dir = Path(dist_colab_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)

    view_path = pool_dir / "views" / f"{view_id}.json"
    if not view_path.is_file():
        raise FileNotFoundError(f"View JSON not found: {view_path}")
    view_doc = json.loads(view_path.read_text(encoding="utf-8"))
    campaigns = [str(c) for c in (view_doc.get("campaigns") or [])]
    ood_packs = [str(p) for p in (view_doc.get("ood_packs") or [])]

    # Verify locked PVT asset in dist_colab/ matches assets_lock/
    pvt_locked = locate_locked_pvt_asset(pool_dir)
    dist_pvt_path = dist_dir / pvt_locked["filename"]
    if not dist_pvt_path.is_file():
        raise FileNotFoundError(
            f"Locked PVT table not staged in dist_colab: {dist_pvt_path}"
        )
    dist_pvt_sha = compute_sha256(dist_pvt_path)
    if dist_pvt_sha != pvt_locked["sha256"]:
        raise RuntimeError(
            f"Staged PVT SHA-256 mismatch: dist_colab={dist_pvt_sha}, "
            f"assets_lock={pvt_locked['sha256']}"
        )

    git_info = get_git_lineage(repo_root=repo_root, require_clean=False)
    git_sha = str(git_info.get("git_sha", "unknown"))
    if git_sha == "unknown":
        git_sha = str((view_doc.get("metadata") or {}).get("engine_git_sha", "unknown"))

    scada_entry = _summarize_projection_handoff(
        projections_dir=proj_root,
        dist_colab_dir=dist_dir,
        view_id=view_id,
        projection_tag=tag_scada,
        tar_filename=tar_scada,
        require_qa_pass=require_qa_pass,
    )
    clean_entry = _summarize_projection_handoff(
        projections_dir=proj_root,
        dist_colab_dir=dist_dir,
        view_id=view_id,
        projection_tag=tag_clean,
        tar_filename=tar_clean,
        require_qa_pass=require_qa_pass,
    )

    scaling_views_present = [
        vid
        for vid, _, _ in SCALING_VIEW_SPECS
        if (pool_dir / "views" / f"{vid}.json").is_file()
    ]
    if view_id not in scaling_views_present:
        scaling_views_present.append(view_id)

    pvt_asset_entry = {
        "filename": pvt_locked["filename"],
        "sha256": pvt_locked["sha256"],
        "sha256_8": pvt_locked["sha256_8"],
        "size_bytes": pvt_locked["size_bytes"],
    }

    manifest: Dict[str, Any] = {
        "schema_version": HANDOFF_MANIFEST_SCHEMA_VERSION,
        "spec_id": OPS_SPEC_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_branch": str(git_info.get("git_branch", "unknown")),
        "git_dirty": bool(git_info.get("git_dirty", True)),
        "view_id": str(view_id),
        "scaling_views": scaling_views_present,
        "campaigns": campaigns,
        "ood_packs": ood_packs,
        "pvt_filename": pvt_locked["filename"],
        "pvt_sha256": pvt_locked["sha256"],
        "pvt_asset": pvt_asset_entry,
        "overall_qa_passed": bool(scada_entry["qa_passed"] and clean_entry["qa_passed"]),
        "projections": {
            "modal_scada": scada_entry,
            "modal_clean": clean_entry,
        },
    }

    out_path = dist_dir / "prod8k_handoff_manifest.json"
    tmp_path = dist_dir / ".prod8k_handoff_manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return manifest


def write_sha256sums(
    dist_colab_dir: Union[str, Path],
    filenames: Sequence[str],
    output_name: str = "sha256sums.txt",
) -> Path:
    """Write GNU ``sha256sum``-compatible checksum manifest with relative basenames."""
    dist_dir = Path(dist_colab_dir)
    lines: List[str] = []
    for name in filenames:
        rel = Path(name).name
        target = dist_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Cannot hash missing file in dist_colab: {target}")
        digest = compute_sha256(target)
        lines.append(f"{digest}  {rel}\n")

    out_path = dist_dir / output_name
    tmp_path = dist_dir / f".{output_name}.tmp"
    tmp_path.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def write_tree_sha256sums(
    bundle_dir: Union[str, Path],
    rel_paths: Sequence[Union[str, Path]],
    output_name: str = "sha256sums.txt",
) -> Path:
    """Write GNU ``sha256sum``-compatible checksum manifest for relative POSIX paths under *bundle_dir*."""
    root = Path(bundle_dir)
    lines: List[str] = []
    seen: set[str] = set()
    for rel in sorted(Path(p).as_posix() for p in rel_paths):
        if rel in seen:
            continue
        seen.add(rel)
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Cannot hash missing file in Kaggle bundle: {target}")
        digest = compute_sha256(target)
        lines.append(f"{digest}  {rel}\n")

    out_path = root / output_name
    tmp_path = root / f".{output_name}.tmp"
    tmp_path.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def _resolve_kaggle_metadata_template(
    explicit_path: Optional[Union[str, Path]],
    default_rel_path: str,
    repo_root: Union[str, Path],
) -> Path:
    """Locate a Kaggle ``dataset-metadata.json`` template from explicit arg, *repo_root*, or ``REPO_ROOT``."""
    if explicit_path is not None:
        cand = Path(explicit_path)
        if not cand.is_file():
            raise FileNotFoundError(f"Kaggle dataset metadata template not found: {cand}")
        return cand

    for base in (Path(repo_root), REPO_ROOT):
        cand = base / default_rel_path
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Kaggle dataset metadata template '{default_rel_path}' not found under "
        f"repo_root={repo_root} or {REPO_ROOT}"
    )


def _validate_and_summarize_kaggle_projection(
    *,
    projections_dir: Path,
    view_id: str,
    projection_tag: str,
    require_qa_pass: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Validate required Phase-2 artifacts & QA verdict before staging a Kaggle dataset."""
    proj_dir_name = f"{view_id}__{projection_tag}"
    proj_dir = projections_dir / proj_dir_name
    shards_dir = proj_dir / "shards"

    if not proj_dir.is_dir():
        raise FileNotFoundError(f"Projection directory not found: {proj_dir}")
    if not shards_dir.is_dir():
        raise FileNotFoundError(f"Projection '{projection_tag}' missing shards/: {shards_dir}")

    shard_files = sorted(p for p in shards_dir.rglob("*.parquet") if p.is_file())
    if not shard_files:
        raise FileNotFoundError(f"Projection '{projection_tag}' contains no .parquet shards under {shards_dir}")

    for req_name in KAGGLE_PROJECTION_REQUIRED_FILES:
        req_path = proj_dir / req_name
        if not req_path.is_file():
            raise FileNotFoundError(f"Projection '{projection_tag}' missing {req_name}: {req_path}")

    prepare_card = json.loads((proj_dir / "prepare_card.json").read_text(encoding="utf-8"))
    qa_report = json.loads((proj_dir / "qa_report.json").read_text(encoding="utf-8"))

    qa_passed = bool(qa_report.get("overall_passed", False))
    qa_exit_code = int(qa_report.get("exit_code", 2))
    failed_gates = [str(g) for g in (qa_report.get("failed_gates") or [])]
    iso_metrics = qa_report.get("iso_5259_2_metrics") or []
    qa_gates_total = int(len(iso_metrics))
    qa_gates_passed = int(sum(1 for m in iso_metrics if bool(m.get("passed", False))))

    if require_qa_pass and (not qa_passed or qa_exit_code != 0):
        raise RuntimeError(
            f"Refusing to export Kaggle dataset: QA audit failed for '{projection_tag}' "
            f"(overall_passed={qa_passed}, exit_code={qa_exit_code}, failed_gates={failed_gates})."
        )

    counts = prepare_card.get("counts", {}) or {}
    summary = {
        "projection_tag": str(projection_tag),
        "projection_dir_name": proj_dir_name,
        "normalization_sha256": compute_sha256(proj_dir / "normalization.json"),
        "modal_basis_sha256": compute_sha256(proj_dir / "modal_basis.npz"),
        "prepare_card_sha256": compute_sha256(proj_dir / "prepare_card.json"),
        "qa_report_sha256": compute_sha256(proj_dir / "qa_report.json"),
        "qa_passed": qa_passed,
        "qa_exit_code": qa_exit_code,
        "qa_gates_passed": qa_gates_passed,
        "qa_gates_total": qa_gates_total,
        "failed_gates": failed_gates,
        "splits": list(prepare_card.get("splits") or []),
        "n_windows_by_split": dict(counts.get("n_windows_by_split") or {}),
        "n_shard_files": int(len(shard_files)),
        "total_shard_bytes": int(sum(p.stat().st_size for p in shard_files)),
        "gate_c4_baseline_rmse": extract_gate_c4_rmse_table(qa_report),
    }
    return proj_dir, summary


def _stage_single_kaggle_bundle(
    *,
    bundle_dir: Path,
    bundle_variant: str,
    src_proj_dir: Path,
    proj_summary: Mapping[str, Any],
    pvt_locked: Mapping[str, Any],
    metadata_template: Path,
    base_manifest_fields: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble one self-contained Kaggle dataset directory (e.g. ``dist_kaggle/prod8k_scada/``)."""
    meta_text = metadata_template.read_text(encoding="utf-8")
    meta_doc = json.loads(meta_text)
    meta_id = str(meta_doc.get("id") or "")
    dataset_slug = meta_id.split("/", 1)[-1] if "/" in meta_id else meta_id

    bundle_dir.mkdir(parents=True, exist_ok=True)
    proj_dir_name = str(proj_summary["projection_dir_name"])
    dst_proj_dir = bundle_dir / proj_dir_name
    tmp_proj_dir = bundle_dir / f".{proj_dir_name}.staging"

    if tmp_proj_dir.exists():
        shutil.rmtree(tmp_proj_dir)
    tmp_proj_dir.mkdir(parents=True, exist_ok=True)

    # Copy only canonical Phase-2 dataset artifacts (shards/ + 4 required files)
    shutil.copytree(src_proj_dir / "shards", tmp_proj_dir / "shards", copy_function=shutil.copy2)
    for req_name in KAGGLE_PROJECTION_REQUIRED_FILES:
        shutil.copy2(src_proj_dir / req_name, tmp_proj_dir / req_name)

    if dst_proj_dir.exists():
        shutil.rmtree(dst_proj_dir)
    os.replace(tmp_proj_dir, dst_proj_dir)

    # Stage locked PVT table cleanly (remove any stale PVT filename first)
    for old_pvt in bundle_dir.glob("gerg2008_pvt_50x50_*.npz"):
        old_pvt.unlink()
    dst_pvt = bundle_dir / str(pvt_locked["filename"])
    shutil.copy2(Path(str(pvt_locked["path"])), dst_pvt)
    os.chmod(dst_pvt, 0o644)
    if compute_sha256(dst_pvt) != str(pvt_locked["sha256"]):
        raise RuntimeError(f"Staged PVT SHA-256 mismatch in {bundle_dir}: {dst_pvt}")

    # Copy dataset-metadata.json (excluded from sha256sums.txt because Kaggle strips it on ingest
    # and push_kaggle_assets.sh substitutes <KAGGLE_USERNAME> in a temp staging copy)
    dst_meta = bundle_dir / "dataset-metadata.json"
    tmp_meta = bundle_dir / ".dataset-metadata.json.tmp"
    tmp_meta.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, dst_meta)

    manifest: Dict[str, Any] = {
        **base_manifest_fields,
        "distribution_target": "kaggle_dataset",
        "kaggle_spec_id": KAGGLE_SPEC_ID,
        "kaggle_dataset_slug": dataset_slug,
        "bundle_variant": bundle_variant,
        "overall_qa_passed": bool(proj_summary["qa_passed"]),
        "projections": {
            bundle_variant: dict(proj_summary),
        },
    }
    manifest_path = bundle_dir / "prod8k_handoff_manifest.json"
    tmp_manifest = bundle_dir / ".prod8k_handoff_manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    # Hash every file that lands under /kaggle/input/<slug>/ (excludes dataset-metadata.json & sha256sums.txt)
    rel_files: List[Path] = [
        Path(str(pvt_locked["filename"])),
        Path("prod8k_handoff_manifest.json"),
    ]
    for req_name in KAGGLE_PROJECTION_REQUIRED_FILES:
        rel_files.append(Path(proj_dir_name) / req_name)
    for shard_file in sorted((dst_proj_dir / "shards").rglob("*.parquet")):
        if shard_file.is_file():
            rel_files.append(shard_file.relative_to(bundle_dir))

    sha_path = write_tree_sha256sums(bundle_dir, rel_files, output_name="sha256sums.txt")

    return {
        "bundle_dir": str(bundle_dir.resolve()),
        "kaggle_dataset_slug": dataset_slug,
        "projection_dir": str(dst_proj_dir.resolve()),
        "pvt_filename": str(pvt_locked["filename"]),
        "manifest_path": str(manifest_path.resolve()),
        "sha256sums_path": str(sha_path.resolve()),
        "metadata_path": str(dst_meta.resolve()),
        "n_hashed_files": len(rel_files),
        "manifest": manifest,
    }


def export_kaggle_dataset(
    *,
    physics_pool_dir: Union[str, Path],
    projections_dir: Union[str, Path],
    dist_kaggle_dir: Union[str, Path] = "dist_kaggle",
    view_id: str = "pool-v4.1-prod-8k",
    tag_scada: str = "proj_1h_lh13_lf168_modal_scada",
    tag_clean: str = "proj_1h_lh13_lf168_modal_clean",
    metadata_scada: Optional[Union[str, Path]] = None,
    metadata_clean: Optional[Union[str, Path]] = None,
    include_clean: bool = True,
    repo_root: Union[str, Path] = REPO_ROOT,
    require_qa_pass: bool = True,
) -> Dict[str, Any]:
    """Assemble ``dist_kaggle/prod8k_scada/`` (and optionally ``dist_kaggle/prod8k_clean/``)."""
    pool_dir = Path(physics_pool_dir)
    proj_root = Path(projections_dir)
    dist_root = Path(dist_kaggle_dir)

    view_path = pool_dir / "views" / f"{view_id}.json"
    if not view_path.is_file():
        raise FileNotFoundError(f"View JSON not found: {view_path}")
    view_doc = json.loads(view_path.read_text(encoding="utf-8"))
    campaigns = [str(c) for c in (view_doc.get("campaigns") or [])]
    ood_packs = [str(p) for p in (view_doc.get("ood_packs") or [])]

    pvt_locked = locate_locked_pvt_asset(pool_dir)
    meta_scada_path = _resolve_kaggle_metadata_template(
        metadata_scada,
        "kaggle/datasets/prod8k_scada_metadata.json",
        repo_root,
    )
    meta_clean_path: Optional[Path] = None
    if include_clean:
        meta_clean_path = _resolve_kaggle_metadata_template(
            metadata_clean,
            "kaggle/datasets/prod8k_clean_metadata.json",
            repo_root,
        )

    # Validate both projections BEFORE creating dist_kaggle_dir so QA failures leave no partial export
    src_scada_dir, scada_summary = _validate_and_summarize_kaggle_projection(
        projections_dir=proj_root,
        view_id=view_id,
        projection_tag=tag_scada,
        require_qa_pass=require_qa_pass,
    )
    src_clean_dir: Optional[Path] = None
    clean_summary: Optional[Dict[str, Any]] = None
    if include_clean:
        src_clean_dir, clean_summary = _validate_and_summarize_kaggle_projection(
            projections_dir=proj_root,
            view_id=view_id,
            projection_tag=tag_clean,
            require_qa_pass=require_qa_pass,
        )

    git_info = get_git_lineage(repo_root=repo_root, require_clean=False)
    git_sha = str(git_info.get("git_sha", "unknown"))
    if git_sha == "unknown":
        git_sha = str((view_doc.get("metadata") or {}).get("engine_git_sha", "unknown"))

    scaling_views_present = [
        vid
        for vid, _, _ in SCALING_VIEW_SPECS
        if (pool_dir / "views" / f"{vid}.json").is_file()
    ]
    if view_id not in scaling_views_present:
        scaling_views_present.append(view_id)

    pvt_asset_entry = {
        "filename": pvt_locked["filename"],
        "sha256": pvt_locked["sha256"],
        "sha256_8": pvt_locked["sha256_8"],
        "size_bytes": pvt_locked["size_bytes"],
    }
    base_manifest_fields: Dict[str, Any] = {
        "schema_version": HANDOFF_MANIFEST_SCHEMA_VERSION,
        "spec_id": OPS_SPEC_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_branch": str(git_info.get("git_branch", "unknown")),
        "git_dirty": bool(git_info.get("git_dirty", True)),
        "view_id": str(view_id),
        "scaling_views": scaling_views_present,
        "campaigns": campaigns,
        "ood_packs": ood_packs,
        "pvt_filename": pvt_locked["filename"],
        "pvt_sha256": pvt_locked["sha256"],
        "pvt_asset": pvt_asset_entry,
    }

    dist_root.mkdir(parents=True, exist_ok=True)
    bundles: Dict[str, Any] = {}
    bundles["prod8k_scada"] = _stage_single_kaggle_bundle(
        bundle_dir=dist_root / "prod8k_scada",
        bundle_variant="modal_scada",
        src_proj_dir=src_scada_dir,
        proj_summary=scada_summary,
        pvt_locked=pvt_locked,
        metadata_template=meta_scada_path,
        base_manifest_fields=base_manifest_fields,
    )

    if include_clean and src_clean_dir is not None and clean_summary is not None and meta_clean_path is not None:
        bundles["prod8k_clean"] = _stage_single_kaggle_bundle(
            bundle_dir=dist_root / "prod8k_clean",
            bundle_variant="modal_clean",
            src_proj_dir=src_clean_dir,
            proj_summary=clean_summary,
            pvt_locked=pvt_locked,
            metadata_template=meta_clean_path,
            base_manifest_fields=base_manifest_fields,
        )

    return {
        "dist_kaggle_dir": str(dist_root.resolve()),
        "view_id": str(view_id),
        "git_sha": git_sha,
        "pvt_filename": pvt_locked["filename"],
        "pvt_sha256": pvt_locked["sha256"],
        "bundles": bundles,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SPEC-OPS-8K-V1.0 view, PVT-asset, and Kaggle/Colab handoff helper."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_views = sub.add_parser("emit-views", help="Emit declarative scaling views (2k, 4k, 8k)")
    p_views.add_argument("--physics-pool-dir", type=str, default="data/physics_pool_prod")
    p_views.add_argument("--campaign-prefix", type=str, default=DEFAULT_CAMPAIGN_PREFIX)
    p_views.add_argument("--repo-root", type=str, default=str(REPO_ROOT))
    p_views.add_argument("--production", action="store_true")

    p_pvt = sub.add_parser("locate-pvt", help="Locate and verify locked GERG-2008 PVT .npz")
    p_pvt.add_argument("--physics-pool-dir", type=str, default="data/physics_pool_prod")
    p_pvt.add_argument(
        "--field",
        type=str,
        choices=("json", "path", "filename", "sha256"),
        default="json",
    )

    p_kag = sub.add_parser(
        "export-kaggle-dataset",
        help="Assemble dist_kaggle/prod8k_scada/ (and prod8k_clean/) Kaggle Dataset staging directories",
    )
    p_kag.add_argument("--physics-pool-dir", type=str, default="data/physics_pool_prod")
    p_kag.add_argument("--projections-dir", type=str, default="data/projections_prod")
    p_kag.add_argument("--dist-kaggle-dir", type=str, default="dist_kaggle")
    p_kag.add_argument("--view-id", type=str, default="pool-v4.1-prod-8k")
    p_kag.add_argument("--tag-scada", type=str, default="proj_1h_lh13_lf168_modal_scada")
    p_kag.add_argument("--tag-clean", type=str, default="proj_1h_lh13_lf168_modal_clean")
    p_kag.add_argument("--metadata-scada", type=str, default=None)
    p_kag.add_argument("--metadata-clean", type=str, default=None)
    p_kag.add_argument("--skip-clean", action="store_true", help="Export only prod8k_scada/ (omit prod8k_clean/)")
    p_kag.add_argument("--repo-root", type=str, default=str(REPO_ROOT))

    p_man = sub.add_parser(
        "emit-handoff-manifest",
        help="Legacy helper: emit dist_colab/prod8k_handoff_manifest.json for uncompressed tarballs",
    )
    p_man.add_argument("--physics-pool-dir", type=str, default="data/physics_pool_prod")
    p_man.add_argument("--projections-dir", type=str, default="data/projections_prod")
    p_man.add_argument("--dist-colab-dir", type=str, default="dist_colab")
    p_man.add_argument("--view-id", type=str, default="pool-v4.1-prod-8k")
    p_man.add_argument("--tag-scada", type=str, default="proj_1h_lh13_lf168_modal_scada")
    p_man.add_argument("--tag-clean", type=str, default="proj_1h_lh13_lf168_modal_clean")
    p_man.add_argument("--tar-scada", type=str, default="pipetwin_v4_1_prod8k_modal_scada.tar")
    p_man.add_argument("--tar-clean", type=str, default="pipetwin_v4_1_prod8k_modal_clean.tar")
    p_man.add_argument("--repo-root", type=str, default=str(REPO_ROOT))

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "emit-views":
        res = emit_scaling_views(
            args.physics_pool_dir,
            campaign_prefix=args.campaign_prefix,
            production_mode=bool(args.production),
            repo_root=args.repo_root,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "locate-pvt":
        info = locate_locked_pvt_asset(args.physics_pool_dir)
        if args.field == "json":
            print(json.dumps(info, indent=2))
        else:
            print(info[args.field])
        return 0

    if args.command == "export-kaggle-dataset":
        res = export_kaggle_dataset(
            physics_pool_dir=args.physics_pool_dir,
            projections_dir=args.projections_dir,
            dist_kaggle_dir=args.dist_kaggle_dir,
            view_id=args.view_id,
            tag_scada=args.tag_scada,
            tag_clean=args.tag_clean,
            metadata_scada=args.metadata_scada,
            metadata_clean=args.metadata_clean,
            include_clean=not bool(args.skip_clean),
            repo_root=args.repo_root,
            require_qa_pass=True,
        )
        exported_names = ", ".join(sorted(res["bundles"].keys()))
        print(
            f"[SPEC-KAGGLE-TRAIN-V1.0] Exported Kaggle dataset bundle(s) [{exported_names}] under "
            f"{args.dist_kaggle_dir}/ (git_sha={res['git_sha'][:12]}, view_id={res['view_id']})"
        )
        return 0

    if args.command == "emit-handoff-manifest":
        manifest = emit_handoff_manifest(
            physics_pool_dir=args.physics_pool_dir,
            projections_dir=args.projections_dir,
            dist_colab_dir=args.dist_colab_dir,
            view_id=args.view_id,
            tag_scada=args.tag_scada,
            tag_clean=args.tag_clean,
            tar_scada=args.tar_scada,
            tar_clean=args.tar_clean,
            repo_root=args.repo_root,
            require_qa_pass=True,
        )
        print(
            f"[SPEC-OPS-8K] Wrote {Path(args.dist_colab_dir) / 'prod8k_handoff_manifest.json'} "
            f"(git_sha={manifest['git_sha'][:12]}, view_id={manifest['view_id']}, "
            f"overall_qa_passed={manifest['overall_qa_passed']})"
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

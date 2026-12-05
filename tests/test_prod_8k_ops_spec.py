"""Comprehensive verification suite for SPEC-OPS-8K-V1.0 (Deliverables 1-4).

Independently verifies:
1. Deliverable 1: Production YAMLs (`configs/dg_v4_1_prod8k_{b0,bnext}.yaml`,
   `configs/prepare_v4_1_1h_168h_clean.yaml`) against Pydantic SPEC-DG-V4.1 schemas,
   dyadic 4-block Sobol [0..8191] parity, OOD counts (240 on b0, 0 on bnext), and
   zero-drift / zero-noise / zero-deadband clean oracle behavior.
2. Deliverable 2: Local 8k Runner (`scripts/run_prod_8k_local.sh`, `scripts/prod8k_ops.py`)
   syntax, executable bit, pre-flight guards (dirty git exit 2, disk space floor exit 2,
   clean git repo pass, `.gitignore` production output coverage), resumability
   (`dataset_card.json`), scaling views (`pool-v4.1-prod-{2k,4k,8k}.json`), audit hard-fail
   gate, immutable sealing (`chmod -R a-w`), idempotent re-run post-sealing, uncompressed
   `.tar` layout, `prod8k_handoff_manifest.json` contract, and `sha256sum -c`.
3. Deliverable 3: Colab GPU Notebook (`notebooks/colab_gpu_train_benchmark_v4_1.ipynb`)
   nbformat v4 structure, AST parse of every code cell, mandatory 5-cell bootstrap,
   real end-to-end execution of Cells 1-5 on Pilot-128 (including `sha256sum -c` tamper
   rejection, `FileLocalShuffleSampler`, `normalization.json` SHA-256 check,
   `TorchPVTTable` `m0_eos` parity < 1e-4, `||dP_steady/dk_c||_inf <= 1e-12`, all 5
   architectures with Gate C.2 allowlist enforcement, online MHE hook, and
   `predictions_eval.parquet` export with exact PyArrow schema `sml-predictions-eval-v4.1`).
4. Deliverable 4: Local EDA Studio Hook (`eda_studio/`) CLI & `PIPETWIN_*` env vars,
   synthetic 8k-row `pool-v4.1-prod-8k` fresh-subprocess load latency (< 2.0 s) and peak
   RSS (< 250 MiB), cross-deliverable `predictions_eval.parquet` round-trip discovery +
   multi-model scorecard + 168 h baseline overlay across all 5 splits and `window_class`,
   and headless Streamlit `AppTest` verification of Sections 4.2 & 4.3 sign-off panels.

Strictly non-intrusive: never mutates `configs/simulation_config.json`,
`data/physics_pool/`, or `data/projections/`. All generated outputs stay inside `tmp_path`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import qmc

from data_generation.lineage import compute_sha256
from data_generation.observation import (
    ObservabilityLeakageError,
    apply_virtual_scada,
    derive_rng_obs,
)
from data_generation.ood_generators import generate_ood_packs_from_config
from data_generation.pool_io import (
    MANIFEST_SCHEMA_V4,
    REJECTION_LEDGER_SCHEMA_V4,
    is_sealed,
    resolve_view,
)
from data_generation.prepare_ml import Phase2ProjectionConfig, compile_projection
from data_generation.sampling import (
    load_v4_1_config,
    sample_sobol_unit_hypercube,
)
from eda_studio import ImmutableArtifactError
from eda_studio.cli import (
    ENV_DEFAULT_VIEW,
    ENV_PIPETWIN_DEFAULT_VIEW,
    ENV_PIPETWIN_POOL_DIR,
    ENV_PIPETWIN_PROJ_DIR,
    ENV_PHYSICS_POOL_DIR,
    ENV_PROJECTIONS_DIR,
    build_parser as eda_build_parser,
    build_streamlit_command,
    parse_app_context,
)
from eda_studio.config_schema import (
    DGv41Config,
    PrepareV41Config,
    load_and_validate_yaml,
)
from eda_studio.diagnostics import (
    BASELINE_NAMES,
    evaluate_eval_predictions_scorecard,
    evaluate_window_baselines_live,
    merge_baseline_and_surrogate_scorecards,
    parse_baseline_scorecard,
)
from eda_studio.io_layer import (
    assert_path_mutable,
    clear_all_caches,
    discover_eval_runs,
    discover_views,
    load_eval_predictions_table,
    load_external_surrogate_predictions,
)
from eda_studio.plots import (
    plot_baseline_scorecard,
    plot_window_baseline_overlay,
)
from scripts.prod8k_ops import (
    HANDOFF_MANIFEST_SCHEMA_VERSION,
    KAGGLE_SPEC_ID,
    OPS_SPEC_ID,
    emit_handoff_manifest,
    emit_scaling_views,
    export_kaggle_dataset,
    locate_locked_pvt_asset,
    write_sha256sums,
)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
SIM_CONFIG_JSON: Path = REPO_ROOT / "configs" / "simulation_config.json"
PILOT_POOL_DIR: Path = REPO_ROOT / "data" / "physics_pool"
PILOT_PROJ_DIR: Path = (
    REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
)
CFG_B0: Path = REPO_ROOT / "configs" / "dg_v4_1_prod8k_b0.yaml"
CFG_BNEXT: Path = REPO_ROOT / "configs" / "dg_v4_1_prod8k_bnext.yaml"
CFG_PREP_SCADA: Path = REPO_ROOT / "configs" / "prepare_v4_1_1h_168h.yaml"
CFG_PREP_CLEAN: Path = REPO_ROOT / "configs" / "prepare_v4_1_1h_168h_clean.yaml"
RUNNER_SH: Path = REPO_ROOT / "scripts" / "run_prod_8k_local.sh"
OPS_PY: Path = REPO_ROOT / "scripts" / "prod8k_ops.py"
NOTEBOOK_PATH: Path = REPO_ROOT / "notebooks" / "colab_gpu_train_benchmark_v4_1.ipynb"

EVAL_SPLITS: Tuple[str, ...] = (
    "val",
    "test",
    "ood_v4_0_amplitude",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)
EXPECTED_ARCHITECTURES: Tuple[str, ...] = (
    "GRU",
    "PI-LSTM",
    "FNO",
    "Neural Basis",
    "Transformer",
)


def _unlock_tree(root: Path) -> None:
    """Restore owner write bits so pytest can clean up sealed directories in tmp_path."""
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            os.chmod(dp, dp.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
        except OSError:
            pass
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                try:
                    os.chmod(fp, fp.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR)
                except OSError:
                    pass


def _init_clean_git_repo(repo_dir: Path, *, copy_repo_gitignore: bool = True) -> str:
    """Initialize a fresh clean git repo in tmp_path and return HEAD SHA."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    if copy_repo_gitignore and (REPO_ROOT / ".gitignore").is_file():
        shutil.copy2(REPO_ROOT / ".gitignore", repo_dir / ".gitignore")
    (repo_dir / "README.md").write_text("clean test repo\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "verifier@test.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Verifier"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial clean commit"], cwd=repo_dir, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def _load_notebook_code_cells() -> List[Tuple[str, str]]:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            cid = str(cell.get("id") or f"code_{i}")
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            out.append((cid, src))
    return out


# ==============================================================================
# Deliverable 1 — Production YAMLs & Dyadic 4-Block Sobol Design
# ==============================================================================


def test_prod8k_yamls_pydantic_schema_and_clean_oracle() -> None:
    """D1: Validate all 3 production YAMLs against Pydantic SPEC-DG-V4.1 & verify clean H(x)."""
    assert CFG_B0.is_file(), f"Missing {CFG_B0}"
    assert CFG_BNEXT.is_file(), f"Missing {CFG_BNEXT}"
    assert CFG_PREP_CLEAN.is_file(), f"Missing {CFG_PREP_CLEAN}"

    # 1. Pydantic SPEC-DG-V4.1 schema validation
    m_b0 = load_and_validate_yaml(CFG_B0, kind="phase1_dg")
    m_bnext = load_and_validate_yaml(CFG_BNEXT, kind="phase1_dg")
    m_scada = load_and_validate_yaml(CFG_PREP_SCADA, kind="phase2_prepare")
    m_clean = load_and_validate_yaml(CFG_PREP_CLEAN, kind="phase2_prepare")

    assert isinstance(m_b0, DGv41Config)
    assert isinstance(m_bnext, DGv41Config)
    assert isinstance(m_scada, PrepareV41Config)
    assert isinstance(m_clean, PrepareV41Config)

    # 2. Dyadic block size & pool routing
    assert m_b0.pool.sobol_exponent_m == 11
    assert m_b0.pool.n_candidates == 2048
    assert m_bnext.pool.sobol_exponent_m == 11
    assert m_bnext.pool.n_candidates == 2048
    assert m_b0.pool.master_seed == m_bnext.pool.master_seed == 20261204
    assert m_b0.pool.physics_pool_dir == "data/physics_pool_prod"
    assert m_bnext.pool.physics_pool_dir == "data/physics_pool_prod"
    assert m_b0.pool.projections_dir == "data/projections_prod"
    assert m_bnext.pool.projections_dir == "data/projections_prod"

    # 3. OOD counts: b0 has 3x80 = 240; bnext has 0
    expected_ood_b0 = {
        "ood_v4_0_amplitude": 80,
        "ood_v4_0_corner_mhe": 80,
        "ood_v4_0_functional_zeroshot": 80,
    }
    assert m_b0.pool.ood_counts == expected_ood_b0
    assert sum(m_b0.pool.ood_counts.values()) == 240
    assert sum(m_bnext.pool.ood_counts.values()) == 0
    assert generate_ood_packs_from_config(load_v4_1_config(CFG_BNEXT)) == {}

    # 4. Clean projection YAML matches scada geometry/cadence with zero drift/noise/deadband
    for attr in (
        "cadence_s",
        "base_cadence_s",
        "lookback_knots_lh",
        "forecast_knots_lf",
        "stride_train_h",
        "stride_eval_h",
        "modal_basis",
        "n_interior_modes",
        "n_nodes",
        "n_segments",
        "shard_target_mb",
        "row_group_size",
    ):
        assert getattr(m_clean.phase2_projection, attr) == getattr(m_scada.phase2_projection, attr)

    vs = m_clean.phase2_projection.virtual_scada
    assert vs.trajectory_first_order is True
    assert vs.apply_inlet_drift is False
    assert vs.u_fut_meter_frame is False
    assert vs.sigma_p_bar == 0.0
    assert vs.sigma_m_kg_s == 0.0
    assert vs.sigma_T_K == 0.0
    assert vs.enable_outlet_T_deadband is False
    assert vs.outlet_T_deadband_K == 0.0

    # 5. Functional check: apply_virtual_scada under clean config produces exact zero corruption
    p2_clean = Phase2ProjectionConfig.from_yaml(CFG_PREP_CLEAN)
    n_steps = 241
    t = np.linspace(0.0, 240.0, n_steps)
    traj_clean = {
        "P_in_bar": 62.0 + 1.5 * np.sin(0.1 * t),
        "P_out_bar": 52.0 + 1.1 * np.cos(0.1 * t),
        "m_in_quad_kg_s": 95.0 + 5.0 * np.sin(0.05 * t),
        "m_out_quad_kg_s": 94.0 + 4.5 * np.cos(0.05 * t),
        "T_in_quad_K": 318.5 + 1.2 * np.sin(2.0 * np.pi * t / 24.0),
        "T_out_quad_K": 291.0 + 0.35 * np.sin(2.0 * np.pi * t / 24.0),
    }
    obs = apply_virtual_scada(
        traj_clean,
        eps_drift_kg_s=2.25,  # Non-zero drift prior MUST have zero effect in clean oracle
        rng_obs=derive_rng_obs(scenario_id="clean_oracle_check"),
        config=p2_clean.virtual_scada,
    )
    expected_x = np.column_stack(
        (
            traj_clean["P_in_bar"],
            traj_clean["m_in_quad_kg_s"],
            traj_clean["T_in_quad_K"],
            traj_clean["P_out_bar"],
            traj_clean["m_out_quad_kg_s"],
            traj_clean["T_out_quad_K"],
        )
    )
    expected_u = np.column_stack(
        (
            traj_clean["m_in_quad_kg_s"],
            traj_clean["T_in_quad_K"],
            traj_clean["m_out_quad_kg_s"],
            traj_clean["T_out_quad_K"],
        )
    )
    np.testing.assert_array_equal(obs["X_obs_full"], expected_x)
    np.testing.assert_array_equal(obs["U_sched_full"], expected_u)


def test_dyadic_4block_sobol_8192_parity_and_cli_sobol_start(tmp_path: Path) -> None:
    """D1/D2: Verify 4 dyadic Sobol blocks [0..8191] match single 2^13 scrambled Sobol draw."""
    master_seed = 20261204
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        blocks = [
            sample_sobol_unit_hypercube(11, master_seed, sobol_cursor=k * 2048, dim=7)
            for k in range(4)
        ]
    qmc_warnings = [w for w in caught if "balance" in str(w.message).lower()]
    assert len(qmc_warnings) == 0, f"Unexpected QMC balance warnings: {[str(w.message) for w in qmc_warnings]}"

    stacked = np.vstack(blocks)
    ref = qmc.Sobol(d=7, scramble=True, seed=master_seed).random_base2(m=13)
    assert stacked.shape == (8192, 7)
    np.testing.assert_array_equal(stacked, ref)

    # Verify CLI `--sobol-start` dry-run for Block 2 ([4096, 6144)) with 0 OOD
    pool_tmp = tmp_path / "dry_pool"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_generation.cli",
            "generate",
            "--config",
            str(CFG_BNEXT),
            "--campaign-id",
            "cmp_202612_prod8k_b2",
            "--view-id",
            "pool-v4.1-prod-8k",
            "--sobol-start",
            "4096",
            "--physics-pool-dir",
            str(pool_tmp),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "main_candidates=2048 (sobol [4096, 6144))" in proc.stdout
    assert "ood_packs={}" in proc.stdout


# ==============================================================================
# Deliverable 2 — Local 8k Runner (`scripts/run_prod_8k_local.sh` & `prod8k_ops.py`)
# ==============================================================================


def test_runner_script_syntax_permissions_and_required_guards() -> None:
    """D2: Verify bash -n, +x permission, required env/CLI/guard tokens, and .gitignore coverage."""
    assert RUNNER_SH.is_file(), f"Missing {RUNNER_SH}"
    assert OPS_PY.is_file(), f"Missing {OPS_PY}"
    assert os.access(RUNNER_SH, os.X_OK), f"{RUNNER_SH} must be executable (chmod +x)"

    proc = subprocess.run(["bash", "-n", str(RUNNER_SH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    text = RUNNER_SH.read_text(encoding="utf-8")
    required_tokens = (
        "set -euo pipefail",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "NUMBA_NUM_THREADS=1",
        "MPLBACKEND=Agg",
        "--workers 4",
        "10485760",
        "df --output=avail .",
        "git status --porcelain",
        "validate_repo.py --skip-pytest",
        "dataset_card.json",
        "sleep 15",
        "nice -n 5",
        "systemd-inhibit --what=sleep:idle",
        "proj_1h_lh13_lf168_modal_scada",
        "proj_1h_lh13_lf168_modal_clean",
        "--smoke-dataloader",
        "--verify-steady-branch-grad",
        "--production",
        "chmod -R a-w",
        "PIPETWIN_DIST_KAGGLE_DIR",
        "export-kaggle-dataset",
        "sha256sums.txt",
        "prod8k_handoff_manifest.json",
        "sha256sum -c",
    )
    for tok in required_tokens:
        assert tok in text, f"Missing required SPEC-OPS-8K-V1.0 token in {RUNNER_SH.name}: {tok!r}"


def test_gitignore_keeps_clean_git_tree_across_prod8k_output_dirs(tmp_path: Path) -> None:
    """D2: Production output dirs (physics_pool_prod, projections_prod, dist_kaggle, dist_colab) must not dirty git.

    In a real clean git checkout, Block 0 writes `data/physics_pool_prod/` before Block 1 and
    Stage 4 `audit --production` run `git status --porcelain`. If those generated directories
    are not gitignored, Block 1, resumability re-runs, and `QM-A0-LINEAGE` all hard-fail with exit 2.
    """
    repo_dir = tmp_path / "clean_repo_gitignore_check"
    _init_clean_git_repo(repo_dir, copy_repo_gitignore=True)

    (repo_dir / "data" / "physics_pool_prod" / "campaigns" / "cmp_202612_prod8k_b0").mkdir(parents=True)
    (repo_dir / "data" / "physics_pool_prod" / "campaigns" / "cmp_202612_prod8k_b0" / "dataset_card.json").write_text(
        "{}", encoding="utf-8"
    )
    (repo_dir / "data" / "projections_prod" / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada").mkdir(parents=True)
    (
        repo_dir / "data" / "projections_prod" / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada" / "qa_report.json"
    ).write_text("{}", encoding="utf-8")
    (repo_dir / "dist_colab").mkdir(parents=True)
    (repo_dir / "dist_colab" / "sha256sums.txt").write_text("", encoding="utf-8")
    (repo_dir / "dist_kaggle" / "prod8k_scada").mkdir(parents=True)
    (repo_dir / "dist_kaggle" / "prod8k_scada" / "sha256sums.txt").write_text("", encoding="utf-8")

    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).strip()
    assert porcelain == "", (
        "Production artifact directories dirty git status under repo .gitignore! "
        f"git status --porcelain returned:\n{porcelain}\n"
        "Add data/physics_pool_prod/, data/projections_prod/, dist_kaggle/, and dist_colab/ to .gitignore "
        "so Block 1..3, resume runs, and audit --production do not fail QM-A0-LINEAGE."
    )


def test_runner_preflight_dirty_git_disk_floor_and_clean_pass(tmp_path: Path) -> None:
    """D2: Test dirty-git exit 2, disk-floor exit 2, and clean-repo --preflight-only exit 0."""
    repo_dir = tmp_path / "preflight_repo"
    _init_clean_git_repo(repo_dir, copy_repo_gitignore=False)

    # Stub validate_repo.py committed inside the temp repo so Pre-Flight Guard 4 runs genuinely
    (repo_dir / "validate_repo.py").write_text(
        "import sys\nassert '--skip-pytest' in sys.argv\nprint('VALIDATE_OK')\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "validate_repo.py"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add stub validate_repo"], cwd=repo_dir, check=True)

    base_env = {
        **os.environ,
        "PIPETWIN_REPO_ROOT": str(repo_dir),
        "PIPETWIN_PYTHON": sys.executable,
    }

    # 1. Clean repo -> --preflight-only passes (exit 0)
    ok_proc = subprocess.run(
        [str(RUNNER_SH), "--preflight-only"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, f"Expected exit 0 on clean repo:\n{ok_proc.stdout}\n{ok_proc.stderr}"
    assert "VALIDATE_OK" in ok_proc.stdout

    # 2. Disk floor violation -> exit 2
    disk_proc = subprocess.run(
        [str(RUNNER_SH), "--preflight-only"],
        env={**base_env, "PIPETWIN_MIN_AVAIL_KIB": "999999999999999"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert disk_proc.returncode == 2, f"Expected exit 2 on disk floor fail, got {disk_proc.returncode}"

    # 3. Dirty working tree -> exit 2
    (repo_dir / "uncommitted_change.txt").write_text("dirty\n", encoding="utf-8")
    dirty_proc = subprocess.run(
        [str(RUNNER_SH), "--preflight-only"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dirty_proc.returncode == 2, f"Expected exit 2 on dirty git tree, got {dirty_proc.returncode}"


def test_runner_full_lifecycle_audit_hardfail_views_sealing_and_handoff(tmp_path: Path) -> None:
    """D2: Integration test of run_prod_8k_local.sh covering b0..b3 resumability, scaling views,
    audit hard-stop, chmod -R a-w sealing, idempotent re-run, Kaggle dataset staging, manifest & sha256sum -c."""
    repo_dir = tmp_path / "e2e_runner_repo"
    repo_dir.mkdir(parents=True)
    (repo_dir / ".gitignore").write_text(
        "data/physics_pool_prod/\ndata/projections_prod/\ndist_colab/\ndist_kaggle/\n.stub_calls.log\n",
        encoding="utf-8",
    )
    (repo_dir / "validate_repo.py").write_text("print('STUB_VALIDATE_OK')\n", encoding="utf-8")
    head_sha = _init_clean_git_repo(repo_dir, copy_repo_gitignore=False)

    # Locate real Pilot-128 assets & trajectory shard so emitted views pass real pool_io & eda_studio checks
    pilot_cmp_dir = PILOT_POOL_DIR / "campaigns" / "cmp_202612_pilot_s128"
    pilot_manifest = pq.read_table(pilot_cmp_dir / "manifest.parquet")
    pilot_rej = pq.read_table(pilot_cmp_dir / "rejected" / "rejection_ledger.parquet")
    pilot_card = json.loads((pilot_cmp_dir / "dataset_card.json").read_text(encoding="utf-8"))
    pilot_qa = json.loads((PILOT_PROJ_DIR / "qa_report.json").read_text(encoding="utf-8"))
    pilot_prepare_card = json.loads((PILOT_PROJ_DIR / "prepare_card.json").read_text(encoding="utf-8"))
    pilot_norm_bytes = (PILOT_PROJ_DIR / "normalization.json").read_bytes()
    pilot_modal_bytes = (PILOT_PROJ_DIR / "modal_basis.npz").read_bytes()

    # Build a small stub Python wrapper for `data_generation.cli` that mirrors real artifacts fast
    stub_pkg_dir = tmp_path / "stub_pypath"
    stub_dg = stub_pkg_dir / "data_generation"
    stub_dg.mkdir(parents=True)
    (stub_dg / "__init__.py").write_text("", encoding="utf-8")
    (stub_dg / "cli.py").write_text(
        f"""
import argparse, json, os, shutil, sys
from pathlib import Path
import pyarrow.parquet as pq

REAL_POOL = Path({str(PILOT_POOL_DIR)!r})
REAL_PROJ = Path({str(PILOT_PROJ_DIR)!r})
CALL_LOG = Path(os.environ["STUB_CALL_LOG"])

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--config")
    g.add_argument("--campaign-id")
    g.add_argument("--view-id")
    g.add_argument("--sobol-start", type=int)
    g.add_argument("--physics-pool-dir")
    g.add_argument("--workers", type=int)
    g.add_argument("--production", action="store_true")

    pr = sub.add_parser("prepare-ml")
    pr.add_argument("--config")
    pr.add_argument("--view-id")
    pr.add_argument("--projection-tag")
    pr.add_argument("--physics-pool-dir")
    pr.add_argument("--projections-dir")

    au = sub.add_parser("audit")
    au.add_argument("--view-id")
    au.add_argument("--projection-tag")
    au.add_argument("--physics-pool-dir")
    au.add_argument("--projections-dir")
    au.add_argument("--smoke-dataloader", action="store_true")
    au.add_argument("--verify-steady-branch-grad", action="store_true")
    au.add_argument("--production", action="store_true")

    args = p.parse_args()
    with CALL_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(vars(args)) + "\\n")

    if args.cmd == "generate":
        pool = Path(args.physics_pool_dir)
        # Copy assets_lock once
        lock_dst = pool / "assets_lock"
        if not lock_dst.exists():
            shutil.copytree(REAL_POOL / "assets_lock", lock_dst)
            shutil.copy2(REAL_POOL / "pool_registry.json", pool / "pool_registry.json")
        # Copy 3 OOD packs on b0 only
        if args.campaign_id.endswith("_b0"):
            for pname in ("ood_v4_0_amplitude", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot"):
                odst = pool / "ood_packs" / pname
                if not odst.exists():
                    shutil.copytree(REAL_POOL / "ood_packs" / pname, odst)
        cdir = pool / "campaigns" / args.campaign_id
        if not cdir.exists():
            shutil.copytree(REAL_POOL / "campaigns" / "cmp_202612_pilot_s128", cdir)
            # Rewrite campaign_id & unique scenario_ids in manifest
            df = pq.read_table(cdir / "manifest.parquet").to_pandas()
            df["campaign_id"] = args.campaign_id
            df["scenario_id"] = [f"{{args.campaign_id}}__s{{i:06d}}" for i in range(len(df))]
            pq.write_table(
                pq.read_table(cdir / "manifest.parquet").drop(["campaign_id", "scenario_id"]),
                cdir / "_tmp.parquet",
            )
            import pyarrow as pa
            from data_generation.pool_io import MANIFEST_SCHEMA_V4
            tbl = pa.Table.from_pandas(df, schema=MANIFEST_SCHEMA_V4, preserve_index=False)
            pq.write_table(tbl, cdir / "manifest.parquet")
            (cdir / "_tmp.parquet").unlink(missing_ok=True)
            card = json.loads((cdir / "dataset_card.json").read_text(encoding="utf-8"))
            card["campaign_id"] = args.campaign_id
            card["git"]["git_sha"] = {head_sha!r}
            card["git"]["git_dirty"] = False
            (cdir / "dataset_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        return

    if args.cmd == "prepare-ml":
        pdir = Path(args.projections_dir) / f"{{args.view_id}}__{{args.projection_tag}}"
        if pdir.exists():
            shutil.rmtree(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_PROJ / "modal_basis.npz", pdir / "modal_basis.npz")
        shutil.copy2(REAL_PROJ / "normalization.json", pdir / "normalization.json")
        card = json.loads((REAL_PROJ / "prepare_card.json").read_text(encoding="utf-8"))
        card["view_id"] = args.view_id
        card["projection_tag"] = args.projection_tag
        (pdir / "prepare_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        (pdir / "shards" / "train").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_PROJ / "shards" / "train" / "shard_0000.parquet", pdir / "shards" / "train" / "shard_0000.parquet")
        return

    if args.cmd == "audit":
        if os.environ.get("STUB_FAIL_AUDIT") == "1":
            sys.exit(2)
        pdir = Path(args.projections_dir) / f"{{args.view_id}}__{{args.projection_tag}}"
        qa = json.loads((REAL_PROJ / "qa_report.json").read_text(encoding="utf-8"))
        qa["view_id"] = args.view_id
        qa["projection_tag"] = args.projection_tag
        qa["overall_passed"] = True
        qa["exit_code"] = 0
        qa["failed_gates"] = []
        (pdir / "qa_report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        return

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )

    # Make real data_generation.pool_io importable inside stub via shim python binary
    wrapper_py = tmp_path / "py_wrapper.sh"
    wrapper_py.write_text(
        f"""#!/usr/bin/env bash
if [[ "$1" == "-m" && "$2" == "data_generation.cli" ]]; then
    shift 2
    exec "{sys.executable}" "{stub_dg / 'cli.py'}" "$@"
else
    exec "{sys.executable}" "$@"
fi
""",
        encoding="utf-8",
    )
    wrapper_py.chmod(0o755)

    call_log = repo_dir / ".stub_calls.log"
    pool_dir = repo_dir / "data" / "physics_pool_prod"
    proj_dir = repo_dir / "data" / "projections_prod"
    dist_dir = repo_dir / "dist_kaggle"

    common_env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PIPETWIN_REPO_ROOT": str(repo_dir),
        "PIPETWIN_PYTHON": str(wrapper_py),
        "PIPETWIN_OPS_HELPER": str(OPS_PY),
        "PIPETWIN_COOLDOWN_S": "0",
        "STUB_CALL_LOG": str(call_log),
    }

    try:
        # Phase A: Audit hard-fail MUST abort BEFORE sealing and BEFORE creating dist_kaggle/
        fail_proc = subprocess.run(
            [str(RUNNER_SH)],
            env={**common_env, "STUB_FAIL_AUDIT": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_proc.returncode == 2, f"Audit hard-fail should exit 2, got {fail_proc.returncode}"
        assert not is_sealed(pool_dir / "campaigns"), "Pool MUST NOT be sealed when audit fails!"
        assert not dist_dir.exists(), "dist_kaggle/ MUST NOT be created when audit fails!"

        # Check all 4 blocks ran with exact sobol_start offsets 0, 2048, 4096, 6144 & --workers 4
        calls_a = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gen_calls_a = [c for c in calls_a if c["cmd"] == "generate"]
        assert [(c["campaign_id"], c["sobol_start"], c["workers"], c["production"]) for c in gen_calls_a] == [
            ("cmp_202612_prod8k_b0", 0, 4, True),
            ("cmp_202612_prod8k_b1", 2048, 4, True),
            ("cmp_202612_prod8k_b2", 4096, 4, True),
            ("cmp_202612_prod8k_b3", 6144, 4, True),
        ]

        # Phase B: Resume run with passing audits -> skips all 4 completed blocks, seals & exports!
        call_log.unlink()
        pass_proc = subprocess.run(
            [str(RUNNER_SH)],
            env={**common_env, "STUB_FAIL_AUDIT": "0"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert pass_proc.returncode == 0, f"Resume run failed:\n{pass_proc.stdout}\n{pass_proc.stderr}"
        calls_b = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [c for c in calls_b if c["cmd"] == "generate"] == [], (
            "Resumability check failed: completed blocks with dataset_card.json were re-generated!"
        )
        audit_calls_b = [c for c in calls_b if c["cmd"] == "audit"]
        assert len(audit_calls_b) == 2
        assert {c["projection_tag"] for c in audit_calls_b} == {
            "proj_1h_lh13_lf168_modal_scada",
            "proj_1h_lh13_lf168_modal_clean",
        }
        assert all(c["smoke_dataloader"] and c["verify_steady_branch_grad"] and c["production"] for c in audit_calls_b)

        # Verify scaling views via BOTH pool_io.resolve_view AND eda_studio.io_layer.discover_views
        expected_campaigns_by_view = {
            "pool-v4.1-prod-2k": ["cmp_202612_prod8k_b0"],
            "pool-v4.1-prod-4k": ["cmp_202612_prod8k_b0", "cmp_202612_prod8k_b1"],
            "pool-v4.1-prod-8k": [f"cmp_202612_prod8k_b{i}" for i in range(4)],
        }
        for vid, exp_cmps in expected_campaigns_by_view.items():
            rv = resolve_view(pool_dir, vid)
            assert rv.campaigns == exp_cmps
            assert sorted(rv.ood_packs) == [
                "ood_v4_0_amplitude",
                "ood_v4_0_corner_mhe",
                "ood_v4_0_functional_zeroshot",
            ]
        eda_views = {v.view_id: v for v in discover_views(pool_dir)}
        assert set(expected_campaigns_by_view.keys()).issubset(eda_views.keys())
        for vid in expected_campaigns_by_view:
            assert eda_views[vid].footer_verified is True

        # Verify immutable sealing on {campaigns, ood_packs, views}
        for sub in ("campaigns", "ood_packs", "views"):
            assert is_sealed(pool_dir / sub), f"{pool_dir / sub} must be sealed read-only (chmod -R a-w)"

        # Verify private Kaggle dataset staging under dist_kaggle/{prod8k_scada,prod8k_clean}/
        for bundle_name, pkey, expected_top, expected_slug in (
            (
                "prod8k_scada",
                "modal_scada",
                "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
                "pipetwin-v4-1-prod8k-scada",
            ),
            (
                "prod8k_clean",
                "modal_clean",
                "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_clean",
                "pipetwin-v4-1-prod8k-clean",
            ),
        ):
            bdir = dist_dir / bundle_name
            assert bdir.is_dir(), f"Missing staged Kaggle dataset directory: {bdir}"
            proj_staged = bdir / expected_top
            for req in ("normalization.json", "modal_basis.npz", "prepare_card.json", "qa_report.json"):
                assert (proj_staged / req).is_file(), f"Missing {req} in {proj_staged}"
            assert (proj_staged / "shards" / "train" / "shard_0000.parquet").is_file()

            meta = json.loads((bdir / "dataset-metadata.json").read_text(encoding="utf-8"))
            assert str(meta.get("id", "")).endswith(f"/{expected_slug}"), meta

            manifest = json.loads((bdir / "prod8k_handoff_manifest.json").read_text(encoding="utf-8"))
            assert manifest["schema_version"] == HANDOFF_MANIFEST_SCHEMA_VERSION
            assert manifest["spec_id"] == OPS_SPEC_ID
            assert manifest["distribution_target"] == "kaggle_dataset"
            assert manifest["kaggle_spec_id"] == KAGGLE_SPEC_ID
            assert manifest["kaggle_dataset_slug"] == expected_slug
            assert manifest["git_sha"] == head_sha
            assert manifest["git_dirty"] is False
            assert manifest["view_id"] == "pool-v4.1-prod-8k"
            assert manifest["overall_qa_passed"] is True
            assert manifest["pvt_filename"].startswith("gerg2008_pvt_50x50_")
            assert (bdir / manifest["pvt_filename"]).is_file()
            assert compute_sha256(bdir / manifest["pvt_filename"]) == manifest["pvt_sha256"]

            pm = manifest["projections"][pkey]
            assert pm["qa_passed"] is True
            assert pm["qa_exit_code"] == 0
            assert len(pm["normalization_sha256"]) == 64
            assert "gate_c4_baseline_rmse" in pm and len(pm["gate_c4_baseline_rmse"]) >= 5

            # Verify sha256sum -c passes cleanly inside each Kaggle bundle directory
            chk = subprocess.run(
                ["sha256sum", "-c", "sha256sums.txt"],
                cwd=bdir,
                capture_output=True,
                text=True,
                check=False,
            )
            assert chk.returncode == 0, f"sha256sum -c failed in {bundle_name}:\n{chk.stdout}\n{chk.stderr}"

        # Phase C: Idempotent re-run AFTER sealing MUST succeed cleanly
        rerun_proc = subprocess.run(
            [str(RUNNER_SH)],
            env={**common_env, "STUB_FAIL_AUDIT": "0"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert rerun_proc.returncode == 0, f"Idempotent post-seal re-run failed:\n{rerun_proc.stdout}\n{rerun_proc.stderr}"
    finally:
        _unlock_tree(pool_dir)


# ==============================================================================
# Deliverable 3 — Colab GPU Notebook & Cross-Deliverable Round-Trip Smoke Test
# ==============================================================================


def test_colab_notebook_structure_ast_and_mandatory_5_cells() -> None:
    """D3: Verify valid nbformat v4 JSON, clean AST on every code cell, and all 5 mandatory cells."""
    assert NOTEBOOK_PATH.is_file(), f"Missing {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5
    assert isinstance(nb.get("metadata"), dict)

    code_cells = _load_notebook_code_cells()
    assert len(code_cells) == 5, f"Expected 5 mandatory bootstrap code cells, got {len(code_cells)}"

    for idx, cell in enumerate(nb["cells"]):
        assert cell.get("cell_type") in ("markdown", "code", "raw")
        assert "source" in cell and "metadata" in cell
        if cell["cell_type"] == "code":
            assert "outputs" in cell and isinstance(cell["outputs"], list)
            assert "execution_count" in cell

    for cid, src in code_cells:
        ast.parse(src, filename=f"{NOTEBOOK_PATH.name}::{cid}")

    c1, c2, c3, c4, c5 = [src for _, src in code_cells]
    # Cell 1: GPU check + git_sha checkout
    assert "torch.cuda.is_available()" in c1
    assert "git_sha" in c1 and "checkout" in c1
    # Cell 2: Drive mount + sha256sum -c
    assert "google.colab" in c2 and "drive.mount" in c2
    assert "sha256sum" in c2 and "sha256sums.txt" in c2
    # Cell 3: Local NVMe staging (/content/pipetwin_data)
    assert "/content/pipetwin_data" in c3 and "tar" in c3
    # Cell 4: FileLocalShuffleSampler + normalization.json SHA-256 + TorchPVTTable m0_eos < 1e-4
    assert "FileLocalShuffleSampler" in c4
    assert "normalization.json" in c4
    assert "TorchPVTTable" in c4 and "1.0e-4" in c4
    # Cell 5: All 5 architectures, all 5 held-out splits, exact predictions_eval.parquet contract
    for arch in EXPECTED_ARCHITECTURES:
        assert f'"{arch}"' in c5, f"Missing architecture {arch!r} in Cell 5"
    for sp in EVAL_SPLITS:
        assert f'"{sp}"' in c5, f"Missing split {sp!r} in Cell 5"
    for col in (
        "scenario_id",
        "t0_s",
        "split",
        "window_class",
        "model_name",
        "P_ends_pred",
        "linepack_pred_kg",
        "alpha_eps_hat",
        "k_c_hat",
        "eps_drift_hat",
    ):
        assert f'"{col}"' in c5, f"Missing predictions_eval.parquet column {col!r} in Cell 5"


def test_colab_cells_end_to_end_smoke_and_eda_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """D3 + Cross-Contract: Execute Cells 1-5 on Pilot-128 in tmp_path & round-trip into eda_studio."""
    # 1. Build a genuine dist_colab/ bundle from Pilot-128 using ops-runner's prod8k_ops.py
    drive_base = tmp_path / "MyDrive" / "pipetwin_v4_1"
    dist_dir = drive_base / "dist_colab"
    runs_dir = drive_base / "runs"
    stage_root = tmp_path / "pipetwin_data"
    dist_dir.mkdir(parents=True)

    # Create a temporary projections dir containing both modal_scada (symlinked) and modal_clean (copied metadata)
    tmp_proj_root = tmp_path / "local_projs"
    tmp_proj_root.mkdir(parents=True, exist_ok=True)
    scada_dir_name = "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
    clean_dir_name = "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_clean"
    (tmp_proj_root / scada_dir_name).symlink_to(PILOT_PROJ_DIR)
    (tmp_proj_root / clean_dir_name).symlink_to(PILOT_PROJ_DIR)

    tar_scada = dist_dir / "pipetwin_v4_1_prod8k_modal_scada.tar"
    tar_clean = dist_dir / "pipetwin_v4_1_prod8k_modal_clean.tar"
    with tarfile.open(tar_scada, "w:") as tf:
        tf.add(PILOT_PROJ_DIR, arcname=scada_dir_name)
    # Lightweight tar for clean so test stays fast
    with tarfile.open(tar_clean, "w:") as tf:
        tf.add(PILOT_PROJ_DIR / "prepare_card.json", arcname=f"{clean_dir_name}/prepare_card.json")

    pvt_info = locate_locked_pvt_asset(PILOT_POOL_DIR)
    pvt_dst = dist_dir / pvt_info["filename"]
    shutil.copy2(pvt_info["path"], pvt_dst)

    manifest = emit_handoff_manifest(
        physics_pool_dir=PILOT_POOL_DIR,
        projections_dir=tmp_proj_root,
        dist_colab_dir=dist_dir,
        view_id="pool-v4.1-pilot",
        tag_scada="proj_1h_lh13_lf168_modal_scada",
        tag_clean="proj_1h_lh13_lf168_modal_clean",
        tar_scada=tar_scada.name,
        tar_clean=tar_clean.name,
        repo_root=REPO_ROOT,
        require_qa_pass=True,
    )
    write_sha256sums(
        dist_dir,
        [tar_scada.name, tar_clean.name, pvt_info["filename"], "prod8k_handoff_manifest.json"],
    )

    # 2. Execute notebook Cells 1-5 sequentially in an isolated namespace
    code_cells = [src for _, src in _load_notebook_code_cells()]
    monkeypatch.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.setenv("PIPETWIN_DRIVE_BASE_DIR", str(drive_base))
    monkeypatch.setenv("PIPETWIN_STAGE_ROOT", str(stage_root))
    monkeypatch.setenv("PIPETWIN_ACTIVE_PROJECTION", "modal_scada")
    monkeypatch.setenv("PIPETWIN_NUM_WORKERS", "0")
    monkeypatch.setenv("PIPETWIN_SKIP_CELL4_AUTO", "1")
    monkeypatch.setenv("PIPETWIN_SKIP_CELL5_AUTO", "1")

    ns: Dict[str, Any] = {}
    for src in code_cells:
        exec(compile(src, str(NOTEBOOK_PATH), "exec"), ns)

    # 3. Verify Cell 2 negative test (tampered PVT file MUST hard-fail sha256sum -c)
    bad_dist = tmp_path / "tampered_dist"
    shutil.copytree(dist_dir, bad_dist)
    with (bad_dist / pvt_info["filename"]).open("r+b") as fh:
        b0 = fh.read(1)
        fh.seek(0)
        fh.write(bytes([b0[0] ^ 0xFF]))
    with pytest.raises(RuntimeError, match="CRYPTOGRAPHIC VERIFICATION FAILED"):
        ns["verify_dist_colab_and_load_manifest"](bad_dist, "modal_scada")

    # 4. Run Cell 4 real smoke test on Pilot-128 staged on local tmp dir
    c4_report = ns["run_cell4_dataloader_and_pvt_smoke_test"](
        ns["ACTIVE_PROJECTION_DIR"],
        ns["STAGED_PVT_PATH"],
        expected_norm_sha256=manifest["projections"]["modal_scada"]["normalization_sha256"],
        stage_root=stage_root,
        batch_size=64,
        num_workers=0,
        pin_memory=False,
    )
    assert c4_report["passed"] is True
    assert c4_report["max_m0_eos_rel_err_f64"] < 1.0e-4
    assert c4_report["max_m0_eos_rel_err_f32"] < 1.0e-4
    assert c4_report["max_solver_m0_eos_rel_err_f64"] < 1.0e-4
    assert c4_report["max_abs_grad_kc"] <= 1.0e-12
    assert c4_report["max_abs_grad_alpha_eps"] > 0.0
    assert c4_report["n_windows_checked"] > 0

    # 5. Verify Gate C.2 observability allowlist rejects unmeasured m0_eos across all 5 architectures
    import torch

    normalizer = ns["PipelineNormalizer"].from_json(ns["ACTIVE_PROJECTION_DIR"] / "normalization.json")
    for arch in EXPECTED_ARCHITECTURES:
        model = ns["build_surrogate_model"](arch, normalizer, d_model=32)
        poisoned_batch = {
            "X_hist": torch.zeros(2, 13, 6),
            "P_0_ends": torch.full((2, 2), 55.0),
            "U_fut": torch.zeros(2, 168, 4),
            "m0_eos": torch.full((2,), 1.5e7),
        }
        with pytest.raises(ObservabilityLeakageError):
            model(poisoned_batch)

    # 6. Run Cell 5 benchmark suite across all 5 architectures & all 5 held-out splits
    bench = ns["run_benchmark_suite"](
        ns["ACTIVE_PROJECTION_DIR"],
        ns["STAGED_PVT_PATH"],
        runs_dir,
        architectures=EXPECTED_ARCHITECTURES,
        run_id="verifier_smoke_run",
        epochs=1,
        batch_size=16,
        d_model=32,
        num_workers=0,
        pin_memory=False,
        max_train_batches=2,
        max_val_batches=1,
        max_eval_batches_per_split=1,
        enable_online_mhe_refinement=False,
        handoff_manifest=manifest,
        active_projection="modal_scada",
    )
    # Also directly verify differentiable online MHE refinement hook on a real batch
    from data_generation.qa_audit import get_torch_gate_d_classes
    from data_generation.prepare_ml import ShardDataset

    _, SteadySolverCls = get_torch_gate_d_classes()
    steady_mhe = SteadySolverCls(npz_path=ns["STAGED_PVT_PATH"], dtype=torch.float64)
    val_ds = ShardDataset.from_projection_dir(ns["ACTIVE_PROJECTION_DIR"], split="val")
    sample_b = val_ds.fetch_batch([0, 1])
    a_ref, k_ref, d_ref = ns["refine_mhe_parameters_online"](
        sample_b["X_hist"],
        torch.tensor([1.0, 1.0], dtype=torch.float32),
        torch.tensor([0.92, 0.92], dtype=torch.float32),
        torch.tensor([0.0, 0.0], dtype=torch.float32),
        steady_mhe,
        n_steps=2,
    )
    assert torch.all(torch.isfinite(a_ref)) and torch.all(torch.isfinite(k_ref)) and torch.all(torch.isfinite(d_ref))
    assert float(a_ref.min()) >= 0.45 and float(a_ref.max()) <= 1.95
    run_out = runs_dir / "verifier_smoke_run"
    pred_pq = run_out / "predictions_eval.parquet"
    assert (run_out / "checkpoint_best.pt").is_file()
    assert (run_out / "metrics_history.json").is_file()
    assert pred_pq.is_file()
    assert bench["best_model"] in EXPECTED_ARCHITECTURES

    # Exact PyArrow schema & metadata equality check (#8 contract)
    pf = pq.ParquetFile(pred_pq)
    assert pf.schema_arrow.equals(ns["PREDICTIONS_EVAL_SCHEMA"], check_metadata=True)
    meta = {k.decode(): v.decode() for k, v in (pf.schema_arrow.metadata or {}).items()}
    assert meta["sml.schema_id"] == "sml-predictions-eval-v4.1"
    assert meta["sml.pressure_unit"] == "bar_abs"
    assert meta["sml.linepack_unit"] == "kg"
    assert meta["sml.p_ends_layout"] == "row_major_168x2_in_out"
    assert meta["sml.forecast_lf"] == "168"

    # 7. Cross-deliverable round-trip into eda_studio (eval_runs/ discovery -> scorecard -> live overlay)
    eda_proj_root = tmp_path / "eda_projections"
    eda_proj_root.mkdir(parents=True, exist_ok=True)
    (eda_proj_root / scada_dir_name).symlink_to(PILOT_PROJ_DIR)
    eval_dest = eda_proj_root / "eval_runs" / "verifier_smoke_run" / "predictions_eval.parquet"
    eval_dest.parent.mkdir(parents=True)
    shutil.copy2(pred_pq, eval_dest)

    discovered = discover_eval_runs(eda_proj_root)
    assert len(discovered) == 1
    assert discovered[0].run_id == "verifier_smoke_run"
    assert set(discovered[0].model_names) == set(EXPECTED_ARCHITECTURES)
    assert set(discovered[0].splits) == set(EVAL_SPLITS)

    bundle = load_eval_predictions_table([discovered[0].file_path])
    assert bundle["n_rows"] == pf.metadata.num_rows
    assert bundle["P_ends_pred"].shape == (bundle["n_rows"], 168, 2)
    assert bundle["linepack_pred_kg"].shape == (bundle["n_rows"], 168)
    assert set(bundle["model_names"]) == set(EXPECTED_ARCHITECTURES)

    # Backward-compatible single-lookup loader also works cleanly
    legacy_map = load_external_surrogate_predictions(eval_dest)
    assert len(legacy_map) > 0
    first_val = next(iter(legacy_map.values()))
    assert first_val["P_ends_pred"].shape == (168, 2)

    sc_res = evaluate_eval_predictions_scorecard(bundle, PILOT_PROJ_DIR)
    assert sc_res["matched_rows"] == bundle["n_rows"]
    assert sc_res["unmatched_rows"] == 0
    sc_df = sc_res["scorecard_df"]
    assert set(sc_df["split"].unique()) == set(EVAL_SPLITS)
    assert set(sc_df["baseline"].unique()) == set(EXPECTED_ARCHITECTURES)
    assert np.all(np.isfinite(sc_df["rmse_bar"].to_numpy(dtype=np.float64)))
    assert not sc_res["mhe_summary_df"].empty

    qa_report = json.loads((PILOT_PROJ_DIR / "qa_report.json").read_text(encoding="utf-8"))
    base_df = parse_baseline_scorecard(qa_report)
    merged_df = merge_baseline_and_surrogate_scorecards(base_df, sc_df)
    assert set(BASELINE_NAMES).issubset(set(merged_df["baseline"].unique()))
    assert set(EXPECTED_ARCHITECTURES).issubset(set(merged_df["baseline"].unique()))

    fig_sc = plot_baseline_scorecard(merged_df, metric="rmse_bar", window_class="overall")
    bar_traces = [tr for tr in fig_sc.data if tr.type == "bar"]
    assert len(bar_traces) == len(BASELINE_NAMES) + len(EXPECTED_ARCHITECTURES)
    assert {tr.legendgroup for tr in bar_traces} == set(BASELINE_NAMES) | set(EXPECTED_ARCHITECTURES)

    # Live 168 h window overlay on a real test window with all 5 Colab surrogates
    from eda_studio.io_layer import read_scenario_windows

    test_row = bundle["meta_df"][bundle["meta_df"]["split"] == "test"].iloc[0]
    sid = str(test_row["scenario_id"])
    t0_s = int(test_row["t0_s"])
    wins = read_scenario_windows(PILOT_PROJ_DIR, sid, split="test", use_cache=False)
    win = next(w for w in wins if int(w["t0_s"]) == t0_s)
    extra_preds = {
        m: {
            "model_name": m,
            "P_ends_pred": bundle["P_ends_pred"][bundle["by_model_key"][m][(sid, t0_s)]],
            "linepack_pred_kg": bundle["linepack_pred_kg"][bundle["by_model_key"][m][(sid, t0_s)]],
        }
        for m in EXPECTED_ARCHITECTURES
    }
    live = evaluate_window_baselines_live(win, extra_predictions=extra_preds)
    assert set(BASELINE_NAMES).issubset(live["predictions"].keys())
    assert set(EXPECTED_ARCHITECTURES).issubset(live["predictions"].keys())
    fig_ov = plot_window_baseline_overlay(live, station="both")
    assert len(fig_ov.data) >= len(BASELINE_NAMES) + len(EXPECTED_ARCHITECTURES)


# ==============================================================================
# Deliverable 4 — Local EDA Studio CLI, 8k Scale Performance & Sign-Off Panels
# ==============================================================================


def test_eda_studio_cli_flags_env_precedence_and_prod_pool_protection() -> None:
    """D4: Verify --physics-pool-dir, --projections-dir, --default-view, --port & PIPETWIN_* env vars."""
    # 1. Explicit SPEC-OPS-8K-V1.0 §4.1 CLI flags
    parser = eda_build_parser(environ={})
    args = parser.parse_args(
        [
            "--physics-pool-dir",
            "data/physics_pool_prod",
            "--projections-dir",
            "data/projections_prod",
            "--default-view",
            "pool-v4.1-prod-8k",
            "--port",
            "8501",
        ]
    )
    cmd, env_ov = build_streamlit_command(args)
    assert "--server.port" in cmd and "8501" in cmd
    assert "--physics-pool-dir" in cmd and "data/physics_pool_prod" in cmd
    assert "--projections-dir" in cmd and "data/projections_prod" in cmd
    assert "--default-view" in cmd and "pool-v4.1-prod-8k" in cmd
    assert env_ov[ENV_PIPETWIN_POOL_DIR] == "data/physics_pool_prod"
    assert env_ov[ENV_PIPETWIN_PROJ_DIR] == "data/projections_prod"
    assert env_ov[ENV_PIPETWIN_DEFAULT_VIEW] == "pool-v4.1-prod-8k"
    assert env_ov[ENV_PHYSICS_POOL_DIR] == "data/physics_pool_prod"
    assert env_ov[ENV_PROJECTIONS_DIR] == "data/projections_prod"
    assert env_ov[ENV_DEFAULT_VIEW] == "pool-v4.1-prod-8k"

    # 2. PIPETWIN_* env vars alone
    ctx_pipetwin = parse_app_context(
        argv=[],
        environ={
            ENV_PIPETWIN_POOL_DIR: "data/physics_pool_prod",
            ENV_PIPETWIN_PROJ_DIR: "data/projections_prod",
            ENV_PIPETWIN_DEFAULT_VIEW: "pool-v4.1-prod-8k",
        },
    )
    assert ctx_pipetwin["physics_pool_dir"] == "data/physics_pool_prod"
    assert ctx_pipetwin["projections_dir"] == "data/projections_prod"
    assert ctx_pipetwin["default_view"] == "pool-v4.1-prod-8k"

    # 3. Precedence: CLI > PIPEPOOL_* > PIPETWIN_* > defaults
    ctx_prec = parse_app_context(
        argv=["--default-view", "cli-view"],
        environ={
            ENV_PIPETWIN_POOL_DIR: "pipetwin-pool",
            ENV_PHYSICS_POOL_DIR: "pipepool-pool",
            ENV_PIPETWIN_PROJ_DIR: "pipetwin-proj",
            ENV_PIPETWIN_DEFAULT_VIEW: "pipetwin-view",
        },
    )
    assert ctx_prec["physics_pool_dir"] == "pipepool-pool"
    assert ctx_prec["projections_dir"] == "pipetwin-proj"
    assert ctx_prec["default_view"] == "cli-view"

    # 4. Immutability guard protects data/physics_pool_prod/ alongside data/physics_pool/
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(REPO_ROOT / "data" / "physics_pool_prod" / "views" / "pool-v4.1-prod-8k.json")


def test_eda_studio_8k_scale_load_latency_and_rss_in_fresh_subprocess(tmp_path: Path) -> None:
    """D4: Synthetic 8,432-row pool-v4.1-prod-8k must load in < 2.0 s with < 250 MiB peak RSS."""
    synth_pool = tmp_path / "physics_pool_prod_8k"
    shutil.copytree(PILOT_POOL_DIR / "assets_lock", synth_pool / "assets_lock")
    shutil.copy2(PILOT_POOL_DIR / "pool_registry.json", synth_pool / "pool_registry.json")

    pilot_cmp = PILOT_POOL_DIR / "campaigns" / "cmp_202612_pilot_s128"
    pilot_df = pq.read_table(pilot_cmp / "manifest.parquet").to_pandas()
    pilot_rej_tbl = pq.read_table(pilot_cmp / "rejected" / "rejection_ledger.parquet")
    pilot_card_bytes = (pilot_cmp / "dataset_card.json").read_bytes()
    sample_shard = next((pilot_cmp / "trajectories").rglob("*.parquet"))

    # Synthesize 4 campaigns x 2,048 rows = 8,192 main scenarios
    for b in range(4):
        cid = f"cmp_202612_prod8k_b{b}"
        cdir = synth_pool / "campaigns" / cid
        traj_dir = cdir / "trajectories" / "split=train"
        traj_dir.mkdir(parents=True)
        (traj_dir / "part-0000.parquet").symlink_to(sample_shard)
        (cdir / "rejected").mkdir(parents=True)
        pq.write_table(pilot_rej_tbl, cdir / "rejected" / "rejection_ledger.parquet")
        (cdir / "dataset_card.json").write_bytes(pilot_card_bytes)

        rep = int(np.ceil(2048 / len(pilot_df)))
        df_b = pd.concat([pilot_df] * rep, ignore_index=True).iloc[:2048].copy()
        df_b["campaign_id"] = cid
        df_b["sobol_idx"] = np.arange(b * 2048, (b + 1) * 2048, dtype=np.int32)
        df_b["scenario_id"] = [f"{cid}__s{idx:06d}" for idx in df_b["sobol_idx"]]
        df_b["file_relpath"] = "trajectories/split=train/part-0000.parquet"
        df_b["row_group_idx"] = np.int32(0)
        tbl_b = pa.Table.from_pandas(df_b, schema=MANIFEST_SCHEMA_V4, preserve_index=False)
        pq.write_table(tbl_b, cdir / "manifest.parquet", compression="zstd")

    # Synthesize 3 OOD packs x 80 rows = 240 OOD scenarios
    for pname in ("ood_v4_0_amplitude", "ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot"):
        odir = synth_pool / "ood_packs" / pname
        (odir / "trajectories").mkdir(parents=True)
        (odir / "trajectories" / "part-0000.parquet").symlink_to(sample_shard)
        (odir / "rejected").mkdir(parents=True)
        pq.write_table(REJECTION_LEDGER_SCHEMA_V4.empty_table(), odir / "rejected" / "rejection_ledger.parquet")
        src_odf = pq.read_table(PILOT_POOL_DIR / "ood_packs" / pname / "manifest.parquet").to_pandas()
        rep_o = int(np.ceil(80 / len(src_odf)))
        df_o = pd.concat([src_odf] * rep_o, ignore_index=True).iloc[:80].copy()
        df_o["scenario_id"] = [f"{pname}__s{i:04d}" for i in range(80)]
        df_o["file_relpath"] = "trajectories/part-0000.parquet"
        df_o["row_group_idx"] = np.int32(0)
        tbl_o = pa.Table.from_pandas(df_o, schema=MANIFEST_SCHEMA_V4, preserve_index=False)
        pq.write_table(tbl_o, odir / "manifest.parquet", compression="zstd")

    emit_scaling_views(synth_pool, production_mode=True, repo_root=REPO_ROOT)

    # Measure in a FRESH subprocess so peak RSS (VmHWM after execve) and cold-load wall time are unbiased
    probe_code = """
import json, resource, time
from pathlib import Path
from eda_studio.io_layer import discover_views, load_view_manifests, get_process_rss_mib

def _read_vmhwm_mib() -> float:
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

pool_dir = Path(__import__("sys").argv[1])
t0 = time.perf_counter()
views = discover_views(pool_dir)
bundle = load_view_manifests(pool_dir, "pool-v4.1-prod-8k", use_cache=False)
elapsed_s = time.perf_counter() - t0
live_rss_mib = get_process_rss_mib()
peak_rss_mib = _read_vmhwm_mib()
print(json.dumps({
    "n_views": len(views),
    "view_ids": [v.view_id for v in views],
    "n_main": len(bundle["manifest_df"]),
    "n_all": len(bundle["all_manifest_df"]),
    "elapsed_s": round(elapsed_s, 4),
    "live_rss_mib": round(live_rss_mib, 2),
    "peak_rss_mib": round(peak_rss_mib, 2),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(synth_pool)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    metrics = json.loads(proc.stdout.strip())
    print(f"[8k_load_metrics] {metrics}")
    assert metrics["n_main"] == 8192
    assert metrics["n_all"] == 8432
    assert "pool-v4.1-prod-8k" in metrics["view_ids"]
    assert metrics["elapsed_s"] < 2.0, f"8k pool load took {metrics['elapsed_s']:.3f}s (>= 2.0s budget)"
    assert metrics["peak_rss_mib"] < 250.0, f"8k pool peak RSS {metrics['peak_rss_mib']:.1f} MiB (>= 250 MiB budget)"
    assert metrics["live_rss_mib"] < 250.0, f"8k pool live RSS {metrics['live_rss_mib']:.1f} MiB (>= 250 MiB budget)"


def test_eda_studio_apptest_section_4_2_and_4_3_signoff_and_arena(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D4: Headless AppTest driving Section 4.2 sign-off panels, A/B diff & Tab 5 Baseline Arena."""
    from streamlit.testing.v1 import AppTest

    clear_all_caches()
    tmp_projs = tmp_path / "projections_prod_test"
    tmp_projs.mkdir(parents=True, exist_ok=True)
    scada_name = "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
    (tmp_projs / scada_name).symlink_to(PILOT_PROJ_DIR)

    # Compile a real modal_clean projection on Pilot-128 inside tmp_path (0 PDE re-runs, ~2.5s)
    compile_projection(
        CFG_PREP_CLEAN,
        view_id="pool-v4.1-pilot",
        projection_tag="proj_1h_lh13_lf168_modal_clean",
        physics_pool_dir=PILOT_POOL_DIR,
        projections_dir=tmp_projs,
    )

    # Synthesize a valid Kaggle-slug predictions_eval.parquet + eval_scorecard.json under eval_runs/
    eval_path = tmp_projs / "eval_runs" / "pipetwin-v4-1-train-pi-gru" / "predictions_eval.parquet"
    eval_path.parent.mkdir(parents=True)
    rows_sid: List[str] = []
    rows_t0: List[int] = []
    rows_sp: List[str] = []
    rows_wc: List[str] = []
    rows_mn: List[str] = []
    rows_p: List[np.ndarray] = []
    rows_lp: List[np.ndarray] = []
    rows_a: List[float] = []
    rows_k: List[float] = []
    rows_d: List[float] = []

    for sp in EVAL_SPLITS:
        tbl = pq.read_table(
            PILOT_PROJ_DIR / "shards" / sp / "shard_0000.parquet",
            columns=["scenario_id", "t0_s", "window_class", "P_ends_fut", "linepack_kg", "alpha_eps", "k_c", "eps_drift_kg_s"],
        ).slice(0, 4)
        for i in range(tbl.num_rows):
            p_true = np.asarray(tbl["P_ends_fut"][i].as_py(), dtype=np.float32).reshape(168, 2)
            lp_true = np.asarray(tbl["linepack_kg"][i].as_py(), dtype=np.float32)
            for m_idx, m_name in enumerate(("GRU", "FNO", "Transformer")):
                rows_sid.append(str(tbl["scenario_id"][i].as_py()))
                rows_t0.append(int(tbl["t0_s"][i].as_py()))
                rows_sp.append(sp)
                rows_wc.append(str(tbl["window_class"][i].as_py()))
                rows_mn.append(m_name)
                rows_p.append((p_true + 0.05 * (m_idx + 1)).reshape(336))
                rows_lp.append(lp_true + 1000.0 * (m_idx + 1))
                rows_a.append(float(tbl["alpha_eps"][i].as_py()) + 0.01)
                rows_k.append(float(tbl["k_c"][i].as_py()) - 0.005)
                rows_d.append(float(tbl["eps_drift_kg_s"][i].as_py()) + 0.02)

    p_flat = pa.array(np.concatenate(rows_p).astype(np.float32), type=pa.float32())
    lp_flat = pa.array(np.concatenate(rows_lp).astype(np.float32), type=pa.float32())
    eval_schema = pa.schema(
        [
            pa.field("scenario_id", pa.string(), nullable=False),
            pa.field("t0_s", pa.int32(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("window_class", pa.string(), nullable=False),
            pa.field("model_name", pa.string(), nullable=False),
            pa.field("P_ends_pred", pa.list_(pa.field("element", pa.float32()), 336), nullable=False),
            pa.field("linepack_pred_kg", pa.list_(pa.field("element", pa.float32()), 168), nullable=False),
            pa.field("alpha_eps_hat", pa.float32(), nullable=True),
            pa.field("k_c_hat", pa.float32(), nullable=True),
            pa.field("eps_drift_hat", pa.float32(), nullable=True),
        ],
        metadata={
            b"sml.schema_id": b"sml-predictions-eval-v4.1",
            b"sml.pressure_unit": b"bar_abs",
            b"sml.linepack_unit": b"kg",
            b"sml.p_ends_layout": b"row_major_168x2_in_out",
            b"sml.forecast_lf": b"168",
        },
    )
    pq.write_table(
        pa.Table.from_arrays(
            [
                pa.array(rows_sid, type=pa.string()),
                pa.array(rows_t0, type=pa.int32()),
                pa.array(rows_sp, type=pa.string()),
                pa.array(rows_wc, type=pa.string()),
                pa.array(rows_mn, type=pa.string()),
                pa.FixedSizeListArray.from_arrays(p_flat, 336),
                pa.FixedSizeListArray.from_arrays(lp_flat, 168),
                pa.array(rows_a, type=pa.float32()),
                pa.array(rows_k, type=pa.float32()),
                pa.array(rows_d, type=pa.float32()),
            ],
            schema=eval_schema,
        ),
        eval_path,
        compression="zstd",
    )
    (eval_path.parent / "eval_scorecard.json").write_text(
        json.dumps(
            {
                "splits": {
                    "val": {"baselines": {"GRU": {"overall": {"rmse_bar": 0.12}}}},
                    "test": {"baselines": {"GRU": {"overall": {"rmse_bar": 0.14}}}},
                    "ood_v4_0_corner_mhe": {"baselines": {"GRU": {"overall": {"rmse_bar": 0.21}}}},
                },
                "gate_c4_reference": {
                    "test": {"causal_steady_weymouth": {"overall": {"rmse_bar": 1.35}}}
                },
            }
        ),
        encoding="utf-8",
    )

    # Verify discover_eval_runs detects slug, scorecard_path, and ignores unrelated parquets
    pq.write_table(pa.table({"foo": [1, 2]}), eval_path.parent / "aux_non_eval.parquet")
    discovered_runs = discover_eval_runs(tmp_projs)
    assert len(discovered_runs) == 1
    assert discovered_runs[0].run_id == "pipetwin-v4-1-train-pi-gru"
    assert discovered_runs[0].scorecard_path == (eval_path.parent / "eval_scorecard.json").resolve()

    monkeypatch.setenv(ENV_PIPETWIN_POOL_DIR, str(PILOT_POOL_DIR))
    monkeypatch.setenv(ENV_PIPETWIN_PROJ_DIR, str(tmp_projs))
    monkeypatch.setenv(ENV_PIPETWIN_DEFAULT_VIEW, "pool-v4.1-pilot")
    monkeypatch.delenv(ENV_PHYSICS_POOL_DIR, raising=False)
    monkeypatch.delenv(ENV_PROJECTIONS_DIR, raising=False)
    monkeypatch.delenv(ENV_DEFAULT_VIEW, raising=False)

    at = AppTest.from_file(str(REPO_ROOT / "eda_studio" / "app.py"), default_timeout=45)
    at.run()
    assert len(at.exception) == 0, f"Startup exceptions: {[str(e) for e in at.exception]}"
    assert len(at.sidebar) == 0

    # Tab 1: Open QA & 4/4 assets_lock SHA-256 panel (Section 4.2 item 4)
    at.session_state["v1_qa_expander"] = True
    at.run()
    assert len(at.exception) == 0
    assert any("4 / 4 MATCH" in str(m.value) for m in at.metric), [m.value for m in at.metric]

    # Tab 2: Open Gate A.1 5x5 quintile, [q05,q95] ODD containment & rejection ledger (Section 4.2 item 1)
    tab_labels = [t.label for t in at.tabs]
    at.session_state["main_tabs"] = tab_labels[1]
    at.run()
    at.session_state["v2_gate_a1_expander"] = True
    at.run()
    assert len(at.exception) == 0
    assert any("v2_quintile_heatmap" == getattr(c, "key", None) for c in at.get("plotly_chart"))

    # Tab 3: Quick-jump preset + 240h trajectory & 40-node spatial profile (Section 4.2 item 2)
    at.session_state["main_tabs"] = tab_labels[2]
    at.run()
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) == 3

    # Tab 4 + Tab 5 Arena: A/B modal_scada vs modal_clean + auto-expanded Colab Baseline Arena (Section 4.2 item 3 & 4.3)
    at.session_state["main_tabs"] = tab_labels[3]
    at.run()
    assert len(at.exception) == 0, f"Tab 4 / Baseline Arena exceptions: {[str(e) for e in at.exception]}"
    chart_keys = {getattr(c, "key", None) for c in at.get("plotly_chart")}
    assert "v4_causal_split" in chart_keys
    assert "v5_scorecard_chart" in chart_keys
    assert "v5_window_overlay" in chart_keys
    sel_keys = {getattr(s, "key", None) for s in at.selectbox}
    assert "v4_proj_a" in sel_keys and "v4_proj_b" in sel_keys


def test_shared_simulation_config_json_immutable() -> None:
    """Hygiene: Ensure configs/simulation_config.json remains valid JSON and readable."""
    doc = json.loads(SIM_CONFIG_JSON.read_text(encoding="utf-8"))
    for k in ("diameter", "roughness", "n_nodes", "pvt_file", "elevation_file"):
        assert k in doc

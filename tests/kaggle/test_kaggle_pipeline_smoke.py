"""Verification suite for SPEC-KAGGLE-TRAIN-V1.0 (Section 7 Matrix: K-01, K-02, K-03).

Author: Phd. PE. S. E. ZARITA

Verifies:
- K-01 (`test_metadata_manifests_valid`):
  Validates all 8 `kaggle/kernels/*/kernel-metadata.json` manifests, all 8 thin entry
  scripts (`ast.parse`), `kaggle/lib/dataset-metadata.json`,
  `kaggle/datasets/prod8k_{scada,clean}_metadata.json`, shell script syntax, and
  zero Gate R-1 forbidden tokens across all Kaggle assets.
- K-02 (`test_lib_cpu_dry_run` + `test_synthetic_projection_fallback_hermetic`):
  Runs an offline CPU dry run of `pipetwin_train` against Pilot-128 shards (with a
  hermetic deterministic synthetic projection fallback in `tmp_path` if absent):
  `TorchPVTTable` `m0_eos` parity `< 1e-4`, `DSTIReconstructor` orthonormality,
  all 4 model architectures (`pi_gru`, `pi_lstm`, `fno_film`, `transformer`)
  forward/backward + finite 5-term `PhysicsInformedLoss` (including `L_grad`
  double-backward), 2-step Stage-A HPO trial with SQLite WAL DB, Layer-1 handoff,
  2-step Stage-B training, 2-iteration frozen-surrogate L-BFGS MHE, exact 10-column
  `predictions_eval.parquet` schema verification, `eda_studio` Tab 5 loader
  compatibility, and `scripts/pull_kaggle_results.sh --verify-only`.
- K-03 (`test_watchdog_and_telemetry_mock`):
  Verifies the 10.5 h `WatchdogTimer` clean `SystemExit(0)` + `ArtifactMirror.sync()`
  + `WATCHDOG_PAUSED` alert (both standalone and inside `run_hpo_kernel` /
  `run_stage_b_kernel`), `telemetry.py` formatters and mocked HTTP transports for
  both `ntfy.sh` and Telegram Bot API + graceful offline degradation, and
  `persistence.py` Layer-1 self-chaining sync + Layer-2 `ArtifactMirror` no-op and
  mocked sync/restore.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from eda_studio.io_layer import load_eval_predictions_table
from scripts import verify_release as vr

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KAGGLE_DIR: Path = REPO_ROOT / "kaggle"
KAGGLE_LIB_DIR: Path = KAGGLE_DIR / "lib"

if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

import pipetwin_train as pt  # noqa: E402
from pipetwin_train import (  # noqa: E402
    ALL_EVAL_SPLITS,
    ArtifactMirror,
    DEFAULT_HPARAMS,
    DELTA_F_SEG_COLUMNS,
    DSTIReconstructor,
    EXPECTED_ALL_SPLITS,
    FORECAST_L_F,
    LOOKBACK_L_H,
    MODEL_REGISTRY,
    MODE_PSI_COLUMNS,
    N_INTERIOR_MODES,
    N_NODES,
    N_SEGMENTS,
    PhysicsInformedLoss,
    PipelineNormalizer,
    THETA_PRIOR_MEAN,
    TelemetryNotifier,
    TorchPVTTable,
    WatchdogTimer,
    build_model,
    discover_projection_assets,
    format_hpo_heartbeat,
    format_session_start,
    format_stage_b_heartbeat,
    format_terminal_event,
    make_dataloader,
    run_hpo_kernel,
    run_stage_b_kernel,
    sync_from_kernel_inputs,
    verify_pvt_parity,
)


PILOT_PROJ_DIR: Path = (
    REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada"
)

EXPECTED_ARCHS: Tuple[str, ...] = ("pi_gru", "pi_lstm", "fno_film", "transformer")

EXPECTED_KERNELS: Dict[str, Dict[str, Any]] = {
    "hpo_pi_gru": {
        "slug": "pipetwin-v4-1-hpo-pi-gru",
        "arch": "pi_gru",
        "stage": "hpo",
        "upstream_slug": None,
    },
    "hpo_pi_lstm": {
        "slug": "pipetwin-v4-1-hpo-pi-lstm",
        "arch": "pi_lstm",
        "stage": "hpo",
        "upstream_slug": None,
    },
    "hpo_fno_film": {
        "slug": "pipetwin-v4-1-hpo-fno-film",
        "arch": "fno_film",
        "stage": "hpo",
        "upstream_slug": None,
    },
    "hpo_transformer": {
        "slug": "pipetwin-v4-1-hpo-transformer",
        "arch": "transformer",
        "stage": "hpo",
        "upstream_slug": None,
    },
    "train_pi_gru": {
        "slug": "pipetwin-v4-1-train-pi-gru",
        "arch": "pi_gru",
        "stage": "train",
        "upstream_slug": "pipetwin-v4-1-hpo-pi-gru",
    },
    "train_pi_lstm": {
        "slug": "pipetwin-v4-1-train-pi-lstm",
        "arch": "pi_lstm",
        "stage": "train",
        "upstream_slug": "pipetwin-v4-1-hpo-pi-lstm",
    },
    "train_fno_film": {
        "slug": "pipetwin-v4-1-train-fno-film",
        "arch": "fno_film",
        "stage": "train",
        "upstream_slug": "pipetwin-v4-1-hpo-fno-film",
    },
    "train_transformer": {
        "slug": "pipetwin-v4-1-train-transformer",
        "arch": "transformer",
        "stage": "train",
        "upstream_slug": "pipetwin-v4-1-hpo-transformer",
    },
    "bench_calibration_pi_gru": {
        "slug": "pipetwin-v4-1-bench-calibration-pi-gru",
        "arch": "pi_gru",
        "stage": "bench",
        "upstream_slug": "pipetwin-v4-1-train-pi-gru",
    },
    "bench_final_multi_arch": {
        "slug": "pipetwin-v4-1-bench-final-multi-arch",
        "arch": None,
        "stage": "bench_final",
        "upstream_slugs": [
            "pipetwin-v4-1-train-pi-gru",
            "pipetwin-v4-1-train-pi-lstm",
            "pipetwin-v4-1-train-fno-film",
            "pipetwin-v4-1-train-transformer",
        ],
    },
}

REQUIRED_PREDICTIONS_EVAL_COLUMNS: Tuple[str, ...] = (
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
)


# ==============================================================================
# Hermetic Helpers (PVT Resolution + Deterministic Synthetic Projection Builder)
# ==============================================================================


def _resolve_pvt_path() -> Path:
    """Locate a locked GERG-2008 PVT `.npz` lookup table in the workspace."""
    candidates: List[Path] = []
    for pattern in (
        "data/physics_pool/assets_lock/gerg2008_pvt_50x50_*.npz",
        "dist_kaggle/prod8k_scada/gerg2008_pvt_50x50_*.npz",
        "dist_colab/gerg2008_pvt_50x50_*.npz",
    ):
        candidates.extend(sorted(REPO_ROOT.glob(pattern)))
    candidates.append(
        REPO_ROOT
        / "lookup_tables"
        / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError("Could not locate any GERG-2008 PVT .npz table in workspace.")


def _make_dst_i_basis(n_modes: int = N_INTERIOR_MODES) -> np.ndarray:
    """Construct the exact orthonormal DST-I basis matrix `Psi` of shape `(38, 38)`."""
    idx = np.arange(1, n_modes + 1, dtype=np.float64)
    scale = math.sqrt(2.0 / float(n_modes + 1))
    return scale * np.sin(math.pi * np.outer(idx, idx) / float(n_modes + 1))


def _build_synthetic_projection_fixture(root_dir: Path, pvt_path: Path) -> Tuple[Path, Path]:
    """Build a deterministic, physically consistent synthetic Phase-2 projection in `root_dir`.

    Used automatically whenever Pilot-128 shards are unavailable, and also tested
    directly to ensure complete test hermetism on clean checkouts.
    """
    proj_dir = root_dir / "pool-v4.1-synth__proj_1h_lh13_lf168_modal_scada"
    shards_root = proj_dir / "shards"
    shards_root.mkdir(parents=True, exist_ok=True)

    # Copy PVT table alongside projection with canonical naming for auto-discovery
    staged_pvt = root_dir / "gerg2008_pvt_50x50_synth000.npz"
    shutil.copy2(pvt_path, staged_pvt)

    # 1. Exact orthonormal DST-I modal_basis.npz
    psi = _make_dst_i_basis(N_INTERIOR_MODES)
    ortho_err = float(np.max(np.abs(psi.T @ psi - np.eye(N_INTERIOR_MODES))))
    np.savez(
        proj_dir / "modal_basis.npz",
        psi=psi.astype(np.float64),
        basis_type=np.asarray("dst_i_orthonormal"),
        n_nodes=np.asarray(N_NODES, dtype=np.int32),
        n_modes=np.asarray(N_INTERIOR_MODES, dtype=np.int32),
        mode_names=np.asarray(MODE_PSI_COLUMNS),
        orthonormality_err=np.asarray(ortho_err, dtype=np.float64),
        source_split=np.asarray("analytical"),
    )

    pvt_table = TorchPVTTable(staged_pvt)
    dsti = DSTIReconstructor(proj_dir / "modal_basis.npz")
    rng = np.random.default_rng(20261205)

    split_specs: Dict[str, Tuple[int, int]] = {
        "train": (6, 2),
        "val": (3, 2),
        "test": (3, 2),
        "ood_v4_0_amplitude": (2, 2),
        "ood_v4_0_corner_mhe": (2, 2),
        "ood_v4_0_functional_zeroshot": (2, 2),
    }
    wclasses = ("steady_state", "mild_transient", "heavy_transient")
    a_tau_by_wc = {
        "steady_state": 0.0,
        "mild_transient": 1.2e-9,
        "heavy_transient": 1.5e-8,
    }

    train_collect: Dict[str, List[np.ndarray]] = {}

    for sp_idx, (split_name, (n_scen, n_origins)) in enumerate(split_specs.items()):
        rows_x_hist: List[np.ndarray] = []
        rows_p0: List[np.ndarray] = []
        rows_u_fut: List[np.ndarray] = []
        rows_p_ends: List[np.ndarray] = []
        rows_mode_dp: List[np.ndarray] = []
        rows_mode_psi: List[np.ndarray] = []
        rows_delta_f: List[np.ndarray] = []
        rows_m0_eos: List[float] = []
        rows_lp: List[np.ndarray] = []
        rows_sid: List[str] = []
        rows_seed: List[str] = []
        rows_t0: List[int] = []
        rows_atau: List[float] = []
        rows_wc: List[str] = []
        rows_alpha: List[float] = []
        rows_kc: List[float] = []
        rows_drift: List[float] = []

        t_grid = np.linspace(0.0, 2.0 * math.pi, FORECAST_L_F, dtype=np.float32)

        for s in range(n_scen):
            sid = f"synth_{split_name}_{s:03d}"
            alpha_eps = float(0.85 + 0.12 * ((s + sp_idx) % 5))
            k_c = float(0.90 + 0.04 * ((s + sp_idx) % 4))
            eps_drift = float(-0.5 + 0.6 * ((s + sp_idx) % 5))

            for o in range(n_origins):
                wc = wclasses[(s * n_origins + o) % len(wclasses)]
                t0_s = int((12 + o * 12) * 3600)

                p_in_base = float(58.0 + rng.uniform(-3.0, 3.0))
                p_out_base = float(p_in_base - rng.uniform(3.5, 5.5))
                m_base = float(90.0 + rng.uniform(-10.0, 10.0))
                t_in_base = float(319.0 + rng.uniform(-2.0, 2.0))
                t_out_base = float(291.0 + rng.uniform(-2.0, 2.0))

                amp = 0.0 if wc == "steady_state" else (0.6 if wc == "mild_transient" else 1.8)
                p_in_fut = p_in_base + amp * np.sin(t_grid + 0.2 * s)
                p_out_fut = p_out_base + amp * np.cos(t_grid + 0.1 * o)
                p_ends_fut = np.stack([p_in_fut, p_out_fut], axis=-1).astype(np.float32)

                p0_ends = np.array([p_in_base, p_out_base], dtype=np.float32)
                x_hist = np.zeros((LOOKBACK_L_H, 6), dtype=np.float32)
                x_hist[:, 0] = p_in_base
                x_hist[:, 1] = m_base
                x_hist[:, 2] = t_in_base
                x_hist[:, 3] = p_out_base
                x_hist[:, 4] = m_base
                x_hist[:, 5] = t_out_base

                u_fut = np.zeros((FORECAST_L_F, 4), dtype=np.float32)
                u_fut[:, 0] = m_base + (0.0 if wc == "steady_state" else 2.5 * np.sin(t_grid))
                u_fut[:, 1] = t_in_base
                u_fut[:, 2] = m_base + (0.0 if wc == "steady_state" else 2.0 * np.cos(t_grid))
                u_fut[:, 3] = t_out_base

                mode_dp = (p_in_fut - p_out_fut).astype(np.float32)
                mode_psi_mat = np.zeros((FORECAST_L_F, N_INTERIOR_MODES), dtype=np.float32)
                if wc == "steady_state":
                    mode_psi_mat[:, 0] = 2.5
                    mode_psi_mat[:, 1] = 0.0
                else:
                    mode_psi_mat[:, 0] = (2.5 + 0.2 * np.sin(t_grid)).astype(np.float32)
                    mode_psi_mat[:, 1] = (0.4 * np.cos(t_grid)).astype(np.float32)
                delta_f_mat = np.zeros((FORECAST_L_F, N_SEGMENTS), dtype=np.float32)

                # Compute exact EOS linepack & m0_eos via TorchPVTTable so parity < 1e-4 holds!
                with torch.no_grad():
                    p_nodes_t = dsti(
                        torch.from_numpy(p_ends_fut).unsqueeze(0),
                        torch.from_numpy(mode_psi_mat).unsqueeze(0),
                    )
                    lp_t = pvt_table.compute_linepack_eos(
                        p_nodes_t,
                        torch.from_numpy(u_fut[:, 1:2]).unsqueeze(0),
                        torch.from_numpy(u_fut[:, 3:4]).unsqueeze(0),
                        torch.tensor([k_c], dtype=torch.float32),
                    )
                    lp_arr = lp_t[0].numpy().astype(np.float32)
                    m0_val = float(lp_arr[0])

                rows_x_hist.append(x_hist)
                rows_p0.append(p0_ends)
                rows_u_fut.append(u_fut)
                rows_p_ends.append(p_ends_fut)
                rows_mode_dp.append(mode_dp)
                rows_mode_psi.append(mode_psi_mat)
                rows_delta_f.append(delta_f_mat)
                rows_m0_eos.append(m0_val)
                rows_lp.append(lp_arr)
                rows_sid.append(sid)
                rows_seed.append(f"{(sp_idx * 100 + s * 10 + o):08x}")
                rows_t0.append(t0_s)
                rows_atau.append(float(a_tau_by_wc[wc]))
                rows_wc.append(wc)
                rows_alpha.append(alpha_eps)
                rows_kc.append(k_c)
                rows_drift.append(eps_drift)

        arr_x = np.stack(rows_x_hist, axis=0)
        arr_p0 = np.stack(rows_p0, axis=0)
        arr_u = np.stack(rows_u_fut, axis=0)
        arr_pe = np.stack(rows_p_ends, axis=0)
        arr_dp = np.stack(rows_mode_dp, axis=0)
        arr_psi = np.stack(rows_mode_psi, axis=0)
        arr_df = np.stack(rows_delta_f, axis=0)
        arr_m0 = np.asarray(rows_m0_eos, dtype=np.float32)
        arr_lp = np.stack(rows_lp, axis=0)

        if split_name == "train":
            train_collect = {
                "X_hist": arr_x,
                "P_0_ends": arr_p0,
                "U_fut": arr_u,
                "P_ends_fut": arr_pe,
                "mode_dP_bar": arr_dp,
                "mode_psi": arr_psi,
                "delta_F_seg": arr_df,
                "m0_eos": arr_m0,
                "linepack_kg": arr_lp,
            }

        def _fsl(mat: np.ndarray) -> pa.Array:
            flat = np.ascontiguousarray(mat.reshape(-1), dtype=np.float32)
            width = int(mat.size // mat.shape[0])
            return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), width)

        columns: Dict[str, Any] = {
            "X_hist": _fsl(arr_x),
            "P_0_ends": _fsl(arr_p0),
            "U_fut": _fsl(arr_u),
            "P_ends_fut": _fsl(arr_pe),
            "mode_dP_bar": _fsl(arr_dp),
        }
        for m, cname in enumerate(MODE_PSI_COLUMNS):
            columns[cname] = _fsl(arr_psi[:, :, m])
        for j, cname in enumerate(DELTA_F_SEG_COLUMNS):
            columns[cname] = _fsl(arr_df[:, :, j])
        columns.update(
            {
                "m0_eos": pa.array(arr_m0, type=pa.float32()),
                "linepack_kg": _fsl(arr_lp),
                "scenario_id": pa.array(rows_sid, type=pa.string()),
                "seed_hex": pa.array(rows_seed, type=pa.string()),
                "t0_s": pa.array(rows_t0, type=pa.int32()),
                "a_tau": pa.array(rows_atau, type=pa.float64()),
                "window_class": pa.array(rows_wc, type=pa.string()),
                "alpha_eps": pa.array(rows_alpha, type=pa.float32()),
                "k_c": pa.array(rows_kc, type=pa.float32()),
                "eps_drift_kg_s": pa.array(rows_drift, type=pa.float32()),
            }
        )

        sp_dir = shards_root / split_name
        sp_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), sp_dir / "shard_0000.parquet", compression="zstd")

    # 2. Train-only 84-key normalization.json
    def _vec_stats(arr: np.ndarray) -> Dict[str, Any]:
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        std = np.maximum(np.std(flat, axis=0), 1.0e-3)
        return {
            "mean": np.mean(flat, axis=0).tolist(),
            "std": std.tolist(),
            "min": np.min(flat, axis=0).tolist(),
            "max": np.max(flat, axis=0).tolist(),
            "count": int(flat.shape[0]),
        }

    def _scalar_stats(arr: np.ndarray) -> Dict[str, Any]:
        flat = arr.reshape(-1).astype(np.float64)
        std = max(float(np.std(flat)), 1.0e-3)
        return {
            "mean": float(np.mean(flat)),
            "std": std,
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
            "count": int(flat.size),
        }

    stats_map: Dict[str, Any] = {
        "X_hist": _vec_stats(train_collect["X_hist"]),
        "P_0_ends": _vec_stats(train_collect["P_0_ends"]),
        "U_fut": _vec_stats(train_collect["U_fut"]),
        "P_ends_fut": _vec_stats(train_collect["P_ends_fut"]),
        "mode_dP_bar": _scalar_stats(train_collect["mode_dP_bar"]),
        "m0_eos": _scalar_stats(train_collect["m0_eos"]),
        "linepack_kg": _scalar_stats(train_collect["linepack_kg"]),
    }
    for m, cname in enumerate(MODE_PSI_COLUMNS):
        stats_map[cname] = _scalar_stats(train_collect["mode_psi"][:, :, m])
    for j, cname in enumerate(DELTA_F_SEG_COLUMNS):
        stats_map[cname] = _scalar_stats(train_collect["delta_F_seg"][:, :, j])

    norm_doc = {
        "schema_version": "sml-normalization-v4.1",
        "source_split": "train",
        "n_train_windows": int(train_collect["X_hist"].shape[0]),
        "n_train_shards": 1,
        "min_std_threshold": 1.0e-6,
        "expected_tensor_keys": sorted(stats_map.keys()),
        "stats": stats_map,
    }
    (proj_dir / "normalization.json").write_text(json.dumps(norm_doc, indent=2), encoding="utf-8")

    # 3. Minimal prepare_card.json & qa_report.json (with Gate C.4 reference)
    prepare_card = {
        "schema_version": "sml-prepare-card-v4.1",
        "view_id": "pool-v4.1-synth",
        "projection_tag": "proj_1h_lh13_lf168_modal_scada",
        "splits": list(EXPECTED_ALL_SPLITS),
    }
    (proj_dir / "prepare_card.json").write_text(json.dumps(prepare_card, indent=2), encoding="utf-8")

    qa_doc = {
        "schema_id": "sml-qa-report-v4.1",
        "overall_passed": True,
        "exit_code": 0,
        "pillars": {
            "C_ml_readiness": {
                "gates": {
                    "C.4_causal_baselines": {
                        "passed": True,
                        "splits": {
                            sp: {
                                "baselines": {
                                    "causal_steady_weymouth": {
                                        "overall": {"rmse_bar": 1.25},
                                        "steady_state": {"rmse_bar": 0.45},
                                        "mild_transient": {"rmse_bar": 1.10},
                                        "heavy_transient": {"rmse_bar": 1.85},
                                    }
                                }
                            }
                            for sp in ALL_EVAL_SPLITS
                        },
                    }
                }
            }
        },
    }
    (proj_dir / "qa_report.json").write_text(json.dumps(qa_doc, indent=2), encoding="utf-8")
    return proj_dir, staged_pvt


def _resolve_or_build_projection(tmp_path: Path) -> Tuple[Path, Path, bool]:
    """Return `(projection_dir, pvt_path, is_pilot)` using Pilot-128 if present, else synthetic."""
    pvt_path = _resolve_pvt_path()
    if (
        PILOT_PROJ_DIR.is_dir()
        and (PILOT_PROJ_DIR / "normalization.json").is_file()
        and (PILOT_PROJ_DIR / "modal_basis.npz").is_file()
        and (PILOT_PROJ_DIR / "shards" / "train").is_dir()
    ):
        return PILOT_PROJ_DIR, pvt_path, True
    proj_dir, staged_pvt = _build_synthetic_projection_fixture(tmp_path / "synth_proj", pvt_path)
    return proj_dir, staged_pvt, False


def _compact_cpu_hparams(arch: str) -> Dict[str, Any]:
    """Return fast compact hyperparameters per architecture for CPU smoke checks."""
    hp = dict(DEFAULT_HPARAMS[arch])
    hp["batch_size"] = 4
    if arch in ("pi_gru", "pi_lstm"):
        hp["hidden_dim"] = 32
        hp["num_layers"] = 1
        hp["cond_dim"] = 16
        hp["dropout"] = 0.0
    elif arch == "fno_film":
        hp["d_model"] = 32
        hp["n_layers"] = 2
        hp["n_modes"] = 8
        hp["cond_dim"] = 16
        hp["dropout"] = 0.0
    elif arch == "transformer":
        hp["d_model"] = 32
        hp["n_heads"] = 4
        hp["n_layers"] = 2
        hp["cond_dim"] = 16
        hp["dropout"] = 0.0
    return hp


# ==============================================================================
# K-01: Manifests, Kernel Entry Scripts, Shell Scripts & Zero-Leak Gate R-1
# ==============================================================================


def test_metadata_manifests_valid() -> None:
    """K-01: Validate all 8 kernel manifests, 3 dataset manifests, AST parse, and Gate R-1."""
    # 1. Validate dataset manifests
    dataset_manifests: Dict[Path, str] = {
        KAGGLE_DIR / "lib" / "dataset-metadata.json": "pipetwin-train-lib",
        KAGGLE_DIR / "datasets" / "prod8k_scada_metadata.json": "pipetwin-v4-1-prod8k-scada",
        KAGGLE_DIR / "datasets" / "prod8k_clean_metadata.json": "pipetwin-v4-1-prod8k-clean",
    }
    for manifest_path, expected_slug in dataset_manifests.items():
        assert manifest_path.is_file(), f"Missing dataset manifest: {manifest_path}"
        raw = manifest_path.read_text(encoding="utf-8")
        doc = json.loads(raw)
        assert isinstance(doc, dict)
        assert isinstance(doc.get("title"), str) and doc["title"].strip()
        assert 6 <= len(doc["title"]) <= 50, (
            f"{manifest_path}: Kaggle requires dataset title length in [6, 50], got {len(doc['title'])}"
        )
        if "subtitle" in doc and doc["subtitle"] is not None:
            sub = str(doc["subtitle"])
            assert 20 <= len(sub) <= 80, (
                f"{manifest_path}: Kaggle requires dataset subtitle length in [20, 80], got {len(sub)}"
            )
        ds_id = str(doc.get("id", ""))
        assert "/" in ds_id and ds_id.split("/", 1)[1] == expected_slug, (
            f"{manifest_path}: unexpected dataset id {ds_id!r} (expected */{expected_slug})"
        )
        assert doc.get("isPrivate") is True, f"{manifest_path}: dataset must be private"
        licenses = doc.get("licenses")
        assert isinstance(licenses, list) and len(licenses) >= 1
        assert all(isinstance(lic, dict) and lic.get("name") for lic in licenses)

    # 2. Validate exact 8 kernel directories & kernel-metadata.json contracts
    kernels_root = KAGGLE_DIR / "kernels"
    assert kernels_root.is_dir(), f"Missing kernels directory: {kernels_root}"
    actual_kernel_dirs = sorted(p.name for p in kernels_root.iterdir() if p.is_dir())
    assert actual_kernel_dirs == sorted(EXPECTED_KERNELS.keys()), (
        f"Kernel directory mismatch: got {actual_kernel_dirs}, expected {sorted(EXPECTED_KERNELS)}"
    )

    for kdir_name, spec in EXPECTED_KERNELS.items():
        kdir = kernels_root / kdir_name
        meta_path = kdir / "kernel-metadata.json"
        assert meta_path.is_file(), f"Missing kernel manifest: {meta_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        kid = str(meta.get("id", ""))
        assert "/" in kid and kid.split("/", 1)[1] == spec["slug"], (
            f"{meta_path}: unexpected kernel id {kid!r} (expected */{spec['slug']})"
        )
        title = str(meta.get("title", "")).strip()
        assert title, f"{meta_path}: missing title"
        resolved_slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        assert resolved_slug == spec["slug"], (
            f"{meta_path}: title {title!r} slugifies to {resolved_slug!r}, expected {spec['slug']!r}"
        )
        assert meta.get("enable_gpu") is True, f"{meta_path}: enable_gpu must be True"
        assert meta.get("enable_internet") is True, f"{meta_path}: enable_internet must be True"
        assert meta.get("is_private") is True, f"{meta_path}: is_private must be True"
        assert meta.get("kernel_type") == "script", f"{meta_path}: kernel_type must be 'script'"
        assert meta.get("language") == "python", f"{meta_path}: language must be 'python'"

        ds_sources = meta.get("dataset_sources")
        assert isinstance(ds_sources, list), f"{meta_path}: dataset_sources must be a list"
        ds_slugs = {str(s).split("/")[-1] for s in ds_sources}
        assert "pipetwin-v4-1-prod8k-scada" in ds_slugs, (
            f"{meta_path}: missing pipetwin-v4-1-prod8k-scada in dataset_sources"
        )
        assert "pipetwin-train-lib" in ds_slugs, (
            f"{meta_path}: missing pipetwin-train-lib in dataset_sources"
        )

        k_sources = meta.get("kernel_sources")
        assert isinstance(k_sources, list), f"{meta_path}: kernel_sources must be a list"
        k_source_slugs = {str(s).split("/")[-1] for s in k_sources}
        if spec["stage"] in ("train", "bench"):
            assert spec["upstream_slug"] in k_source_slugs, (
                f"{meta_path}: kernel must reference upstream {spec['upstream_slug']!r} "
                f"in kernel_sources (got {k_sources!r})"
            )
        elif spec["stage"] == "bench_final":
            for up_slug in spec["upstream_slugs"]:
                assert up_slug in k_source_slugs, (
                    f"{meta_path}: kernel must reference upstream {up_slug!r} "
                    f"in kernel_sources (got {k_sources!r})"
                )

        code_file = meta.get("code_file")
        assert isinstance(code_file, str) and code_file.endswith(".py")
        script_path = kdir / code_file
        assert script_path.is_file(), f"{meta_path}: code_file does not exist: {script_path}"
        script_src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(script_src, filename=str(script_path))
        assert tree is not None
        if spec["stage"] == "hpo":
            expected_entry = "run_hpo_kernel"
        elif spec["stage"] == "train":
            expected_entry = "run_stage_b_kernel"
        elif spec["stage"] == "bench_final":
            expected_entry = "run_final_multi_arch_benchmark"
        else:
            expected_entry = "run_calibration_benchmark"
        assert expected_entry in script_src, (
            f"{script_path}: missing entry-point call {expected_entry!r}"
        )
        if spec["stage"] in ("hpo", "train"):
            assert spec["arch"] in script_src, f"{script_path}: missing arch {spec['arch']!r}"

    # 3. Zero Gate R-1 forbidden tokens across all manifests, kernel scripts, library, and ops scripts
    files_to_scan: List[Path] = []
    for root in (KAGGLE_DIR,):
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix.lower() in (
                ".json",
                ".py",
                ".md",
                ".sh",
                ".yaml",
                ".yml",
                ".txt",
            ):
                files_to_scan.append(fp)
    for rel_script in (
        "scripts/push_kaggle_assets.sh",
        "scripts/pull_kaggle_results.sh",
        "scripts/run_prod_8k_local.sh",
        "scripts/prod8k_ops.py",
    ):
        sp = REPO_ROOT / rel_script
        assert sp.is_file(), f"Missing required automation script: {sp}"
        files_to_scan.append(sp)

    violations: List[str] = []
    for fp in files_to_scan:
        rel = fp.relative_to(REPO_ROOT).as_posix()
        for v in vr.scan_filename_for_leaks(rel):
            violations.append(v.format_line())
        text = fp.read_text(encoding="utf-8", errors="replace")
        for v in vr.scan_text_for_leaks(text, rel):
            violations.append(v.format_line())
    assert not violations, "Gate R-1 forbidden token(s) found in Kaggle assets:\n" + "\n".join(
        violations
    )

    # 4. Shell script syntax & executable bits
    for rel_sh in (
        "scripts/push_kaggle_assets.sh",
        "scripts/pull_kaggle_results.sh",
        "scripts/run_prod_8k_local.sh",
    ):
        sh_path = REPO_ROOT / rel_sh
        proc = subprocess.run(
            ["bash", "-n", str(sh_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed on {rel_sh}: {proc.stderr}"

    for rel_exec in ("scripts/push_kaggle_assets.sh", "scripts/pull_kaggle_results.sh"):
        mode = (REPO_ROOT / rel_exec).stat().st_mode
        assert bool(mode & stat.S_IXUSR), f"{rel_exec} must be executable (+x)"


# ==============================================================================
# K-02: Offline CPU Dry Run (All 4 Models + HPO WAL + Stage-B + L-BFGS MHE)
# ==============================================================================


def test_synthetic_projection_fallback_hermetic(tmp_path: Path) -> None:
    """Verify the deterministic synthetic projection fallback passes discovery, DST-I, and PVT parity."""
    pvt_path = _resolve_pvt_path()
    proj_dir, staged_pvt = _build_synthetic_projection_fixture(tmp_path / "synth", pvt_path)
    assets = discover_projection_assets(
        data_root=proj_dir.parent,
        projection_dir=proj_dir,
        pvt_path=staged_pvt,
        require_all_splits=True,
    )
    assert set(assets["available_splits"]) == set(EXPECTED_ALL_SPLITS)
    norm = PipelineNormalizer.from_json(assets["normalization_path"])
    assert norm.source_split == "train"
    dsti = DSTIReconstructor(assets["modal_basis_path"])
    assert dsti.orthonormality_err < 1.0e-12
    pvt = TorchPVTTable(assets["pvt_path"])
    parity = verify_pvt_parity(
        assets["projection_dir"],
        pvt,
        modal_basis_path=assets["modal_basis_path"],
        device=torch.device("cpu"),
        tol=1.0e-4,
        max_checked=16,
        split="train",
    )
    assert parity["max_rel_err"] < 1.0e-4


def test_lib_cpu_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """K-02: Offline CPU dry run covering PVT parity, all 4 archs, HPO WAL, Stage-B, MHE & Parquet."""
    proj_dir, pvt_path, _is_pilot = _resolve_or_build_projection(tmp_path)
    monkeypatch.setenv("PIPETWIN_PROJECTION_DIR", str(proj_dir))
    monkeypatch.setenv("PIPETWIN_PVT_PATH", str(pvt_path))
    monkeypatch.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")
    for secret_key in (
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "HF_TOKEN",
        "HF_REPO_ID",
        "NTFY_TOPIC_URL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        monkeypatch.delenv(secret_key, raising=False)

    device = torch.device("cpu")
    assets = discover_projection_assets(
        projection_dir=proj_dir,
        pvt_path=pvt_path,
        require_all_splits=True,
    )
    normalizer = PipelineNormalizer.from_json(assets["normalization_path"])
    dsti = DSTIReconstructor(assets["modal_basis_path"]).to(device)
    pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

    # 1. TorchPVTTable m0_eos parity < 1e-4 & DST-I orthonormality
    assert dsti.orthonormality_err < 1.0e-12
    parity = verify_pvt_parity(
        assets["projection_dir"],
        pvt_table,
        modal_basis_path=assets["modal_basis_path"],
        device=device,
        tol=1.0e-4,
        max_checked=32,
        split="train",
    )
    assert parity["max_rel_err"] < 1.0e-4, f"PVT parity failed: {parity}"

    # 2. Fetch a real batch containing at least one steady_state window for L_grad double-backward
    probe_loader = make_dataloader(
        assets["projection_dir"],
        "train",
        batch_size=12,
        shuffle=False,
        num_workers=0,
        seed=20261205,
        epoch=0,
    )
    raw_batch = next(iter(probe_loader))
    # Guarantee a steady-state window is present in the 4-sample micro-batch
    wc_list = list(raw_batch["window_class"])
    steady_indices = [i for i, wc in enumerate(wc_list) if wc == "steady_state"]
    other_indices = [i for i, wc in enumerate(wc_list) if wc != "steady_state"]
    chosen = (steady_indices[:2] + other_indices[:4])[:4]
    micro_batch: Dict[str, Any] = {}
    for k, v in raw_batch.items():
        if isinstance(v, torch.Tensor):
            micro_batch[k] = v[chosen].clone()
        elif isinstance(v, (list, tuple)):
            micro_batch[k] = [v[i] for i in chosen]
        else:
            micro_batch[k] = v
    if not any(wc == "steady_state" for wc in micro_batch["window_class"]):
        micro_batch["window_class"][0] = "steady_state"
        micro_batch["a_tau"][0] = 0.0
        # Under v2.2 Fix 3 (`per_timestep_future_calm`), a synthetic steady window
        # must also keep its initial future flows calm relative to X_hist.
        micro_batch["U_fut"][0, :24, 0] = micro_batch["X_hist"][0, :, 1].mean()
        micro_batch["U_fut"][0, :24, 2] = micro_batch["X_hist"][0, :, 4].mean()

    # 3. All 4 architectures: forward shapes, finiteness, 5-term loss (with L_grad), finite grads
    assert set(MODEL_REGISTRY.keys()) == set(EXPECTED_ARCHS)
    expected_shapes = {
        "P_ends_fut": (4, FORECAST_L_F, 2),
        "mode_dP_bar": (4, FORECAST_L_F, 1),
        "mode_psi": (4, FORECAST_L_F, N_INTERIOR_MODES),
        "delta_F_seg": (4, FORECAST_L_F, N_SEGMENTS),
        "linepack_kg": (4, FORECAST_L_F, 1),
        "P_nodes_fut": (4, FORECAST_L_F, N_NODES),
    }

    criterion = PhysicsInformedLoss(
        pvt_table=pvt_table,
        normalizer=normalizer,
        w1=1.0,
        w2=0.25,
        w3=0.50,
        w4=1.0,
        w5=0.10,
        e_start=5,
        e_ramp=10,
        grad_every_n_steps=4,
        max_grad_samples=32,
    )

    x_hist_norm = normalizer.norm_x_hist(micro_batch["X_hist"])
    u_fut_norm = normalizer.norm_u_fut(micro_batch["U_fut"])
    theta_norm = normalizer.norm_theta(micro_batch["theta"])

    for arch in EXPECTED_ARCHS:
        model = build_model(
            arch,
            _compact_cpu_hparams(arch),
            normalizer=normalizer,
            dsti=dsti,
            pvt_table=pvt_table,
        ).to(device)
        model.train()
        model.zero_grad(set_to_none=True)

        preds = model(
            x_hist_norm,
            micro_batch["P_0_ends"],
            u_fut_norm,
            theta_norm,
        )
        for out_key, exp_shape in expected_shapes.items():
            assert out_key in preds, f"{arch}: missing output key {out_key!r}"
            tensor = preds[out_key]
            assert tuple(tensor.shape) == exp_shape, (
                f"{arch}.{out_key}: got shape {tuple(tensor.shape)}, expected {exp_shape}"
            )
            assert torch.isfinite(tensor).all(), f"{arch}.{out_key} has non-finite values"

        # Step 0 with epoch=20 (alpha_warm == 1.0): all 5 terms active including L_grad double-backward
        comps = criterion(
            preds,
            micro_batch,
            epoch=20,
            model=model,
            compute_grad_penalty=True,
            step_idx=0,
        )
        total_loss = comps["total"]
        assert torch.isfinite(total_loss), f"{arch}: non-finite total_loss"
        assert float(comps["alpha_warm"].item()) == pytest.approx(1.0)
        for comp_name in ("L_data", "L_mass", "L_eos", "L_modal", "L_grad"):
            val = float(comps[comp_name].item())
            assert math.isfinite(val) and val >= 0.0, (
                f"{arch}: invalid loss component {comp_name}={val}"
            )
        assert float(comps["L_grad"].item()) > 0.0, f"{arch}: expected positive L_grad on step_idx=0"

        total_loss.backward()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        assert trainable_params, f"{arch}: no trainable parameters"
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"{arch}: unused parameter without grad: {name}"
                assert torch.isfinite(param.grad).all(), f"{arch}: non-finite grad in {name}"

        # Step 1: subsampled L_grad skipped cleanly (L_grad == 0.0)
        with torch.no_grad():
            preds_eval = model(
                x_hist_norm,
                micro_batch["P_0_ends"],
                u_fut_norm,
                theta_norm,
            )
            comps_s1 = criterion(
                preds_eval,
                micro_batch,
                epoch=20,
                model=model,
                compute_grad_penalty=True,
                step_idx=1,
            )
            assert torch.isfinite(comps_s1["total"])
            assert float(comps_s1["L_grad"].item()) == 0.0

    # 4. Full 2-step Stage-A HPO trial (SQLite WAL DB in tmp_path)
    hpo_work_dir = tmp_path / "hpo_work"
    hpo_input_root = tmp_path / "hpo_empty_input"
    hpo_input_root.mkdir(parents=True, exist_ok=True)

    hpo_summary = run_hpo_kernel(
        arch="pi_gru",
        work_dir=hpo_work_dir,
        input_root=hpo_input_root,
        n_trials=1,
        hpo_min_epochs=1,
        hpo_max_epochs=1,
        hpo_train_fraction=0.50,
        hpo_e_start=1,
        hpo_e_ramp=1,
        batch_size=8,
        eval_batch_size=16,
        num_workers=0,
        max_train_steps=2,
        max_val_batches=1,
        allow_cpu_fallback=True,
        enable_mirror=False,
        enable_telemetry=False,
    )
    hpo_runs_dir = hpo_work_dir / "runs"
    journal_log_path = hpo_runs_dir / "optuna_pi_gru.log"
    wal_db_path = hpo_runs_dir / "optuna_pi_gru.db"
    best_hp_path = hpo_runs_dir / "best_hparams.json"
    assert journal_log_path.is_file() or wal_db_path.is_file(), (
        f"Missing HPO storage file ({journal_log_path} or {wal_db_path})"
    )
    assert best_hp_path.is_file(), f"Missing HPO best_hparams.json: {best_hp_path}"
    assert math.isfinite(float(hpo_summary["best_j_hpo"]))

    if wal_db_path.is_file():
        conn = sqlite3.connect(str(wal_db_path))
        try:
            jmode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        finally:
            conn.close()
        assert jmode == "wal", f"Expected SQLite WAL journal_mode='wal', got {jmode!r}"

    # 5. Stage-B 2-step training + 5-split eval + 2-iter frozen-surrogate L-BFGS MHE
    # Simulate Kaggle Layer-1 kernel_sources handoff from HPO -> Stage-B
    stage_b_input_root = tmp_path / "kaggle_input_stage_b"
    upstream_hpo_dir = stage_b_input_root / "pipetwin-v4-1-hpo-pi-gru" / "runs"
    upstream_hpo_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_hp_path, upstream_hpo_dir / "best_hparams.json")
    if journal_log_path.is_file():
        shutil.copy2(journal_log_path, upstream_hpo_dir / "optuna_pi_gru.log")
    if wal_db_path.is_file():
        shutil.copy2(wal_db_path, upstream_hpo_dir / "optuna_pi_gru.db")

    stage_b_work_dir = tmp_path / "stage_b_work"
    stage_b_out = run_stage_b_kernel(
        arch="pi_gru",
        work_dir=stage_b_work_dir,
        input_root=stage_b_input_root,
        hparams=_compact_cpu_hparams("pi_gru"),
        stage_b_epochs=1,
        patience=2,
        e_start=0,
        e_ramp=1,
        batch_size=8,
        eval_batch_size=16,
        num_workers=0,
        max_train_steps=2,
        max_val_batches=1,
        max_eval_batches=1,
        run_mhe=True,
        mhe_splits=("ood_v4_0_corner_mhe",),
        mhe_window_hours=24,
        mhe_max_iter=2,
        mhe_max_scenarios=1,
        use_ddp=False,
        allow_cpu_fallback=True,
        enable_mirror=False,
        enable_telemetry=False,
    )

    stage_b_runs_dir = stage_b_work_dir / "runs"
    assert (stage_b_runs_dir / "best_hparams.json").is_file(), "Layer-1 handoff missed best_hparams.json"
    assert (stage_b_runs_dir / "checkpoint_last.pt").is_file()
    assert (stage_b_runs_dir / "checkpoint_best.pt").is_file()
    assert (stage_b_runs_dir / "metrics_history.json").is_file()

    scorecard_path = Path(stage_b_out["eval_scorecard_path"])
    pred_path = Path(stage_b_out["predictions_eval_path"])
    assert scorecard_path.is_file()
    assert pred_path.is_file()

    # 6. Validate predictions_eval.parquet exact schema & finiteness
    table = pq.read_table(pred_path)
    assert table.num_rows > 0, "predictions_eval.parquet must be non-empty"
    assert tuple(table.column_names) == REQUIRED_PREDICTIONS_EVAL_COLUMNS, (
        f"Schema mismatch: got {table.column_names}, expected {list(REQUIRED_PREDICTIONS_EVAL_COLUMNS)}"
    )

    model_col = table.column("model_name").to_pylist()
    model_names = set(model_col)
    assert "pi_gru" in model_names, f"Base surrogate missing from model_name: {model_names}"
    assert "pi_gru_mhe" in model_names, f"MHE surrogate missing from model_name: {model_names}"

    mhe_mask = np.asarray([m == "pi_gru_mhe" for m in model_col], dtype=bool)
    assert int(np.sum(mhe_mask)) > 0
    for scalar_col in ("alpha_eps_hat", "k_c_hat", "eps_drift_hat"):
        vals = np.asarray(table.column(scalar_col).to_numpy(zero_copy_only=False), dtype=np.float64)
        assert np.all(np.isfinite(vals[mhe_mask])), f"Non-finite MHE values in {scalar_col}"
        # Base rows may be null (NaN), never +/-inf
        assert not np.any(np.isinf(vals)), f"Infinite values in {scalar_col}"
    for vec_col, exp_len in (("P_ends_pred", FORECAST_L_F * 2), ("linepack_pred_kg", FORECAST_L_F)):
        rows = table.column(vec_col).to_pylist()
        for row in rows[:8]:
            arr = np.asarray(row, dtype=np.float64)
            assert arr.size == exp_len, f"{vec_col} length {arr.size} != {exp_len}"
            assert np.all(np.isfinite(arr)), f"Non-finite values in {vec_col}"

    # Verify compatibility with eda_studio Tab 5 loader
    eda_loaded = load_eval_predictions_table(pred_path)
    assert len(eda_loaded["meta_df"]) == table.num_rows
    assert eda_loaded["P_ends_pred"].shape == (table.num_rows, FORECAST_L_F, 2)
    assert eda_loaded["linepack_pred_kg"].shape == (table.num_rows, FORECAST_L_F)
    assert {"pi_gru", "pi_gru_mhe"}.issubset(set(eda_loaded["model_names"]))

    # Verify pull_kaggle_results.sh --verify-only validates this exact parquet cleanly
    pull_proc = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "pull_kaggle_results.sh"),
            "pipetwin-v4-1-train-pi-gru",
            "--verify-only",
            "--dest",
            str(stage_b_runs_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert pull_proc.returncode == 0, (
        f"pull_kaggle_results.sh --verify-only failed:\nSTDOUT:\n{pull_proc.stdout}\nSTDERR:\n{pull_proc.stderr}"
    )


# ==============================================================================
# K-03: 10.5 h Watchdog, Telemetry Webhooks & Dual-Layer Persistence Mock Suite
# ==============================================================================


class _MockHTTPResponse:
    """Minimal context-manager HTTP response for mocking `urllib.request.urlopen`."""

    def __init__(self, status: int = 200, body: bytes = b'{"ok": true}') -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def test_watchdog_and_telemetry_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """K-03: Verify 10.5 h watchdog SystemExit(0), ntfy/Telegram mocks, graceful fallback & L1/L2 persistence."""
    for secret_key in (
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "HF_TOKEN",
        "HF_REPO_ID",
        "NTFY_TOPIC_URL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        monkeypatch.delenv(secret_key, raising=False)

    # 1. Exact message formatters (Session Start, Progress Heartbeat, Terminal Events)
    start_msg = format_session_start(
        "pi_gru",
        "Stage-B",
        kernel_slug="pipetwin-v4-1-train-pi-gru",
        gpus="2x Tesla T4",
        resumed_info="resumed ep 015/080",
    )
    assert "[PI-GRU Stage-B | START]" in start_msg
    assert "pipetwin-v4-1-train-pi-gru" in start_msg
    assert "2x Tesla T4" in start_msg
    assert "resumed ep 015/080" in start_msg

    hb_msg = format_stage_b_heartbeat(
        "pi_gru",
        20,
        80,
        val_rmse_bar=0.124,
        heavy_rmse_bar=0.148,
        linepack_rmse_t=138.4,
        j_hpo=0.312,
        sec_per_epoch=58.0,
    )
    assert hb_msg == (
        "[PI-GRU Stage-B | ep 020/080] val=0.124 bar (heavy=0.148) | lp=138.4 t | J=0.312 | 58s/ep"
    )

    hpo_hb = format_hpo_heartbeat(
        "fno_film",
        trial_number=3,
        n_finished=4,
        n_target=12,
        trial_j_hpo=0.412,
        best_j_hpo=0.389,
        gpu_id="cuda:1",
        elapsed_h=1.25,
    )
    assert "[FNO-FiLM Stage-A | trial 04/12]" in hpo_hb
    assert "J=0.412 (best=0.389)" in hpo_hb
    assert "cuda:1" in hpo_hb

    completed_msg = format_terminal_event(
        "pi_gru",
        "Stage-B",
        "COMPLETED",
        test_rmse_bar=0.142,
        test_weymouth_rmse_bar=1.210,
        ood_corner_rmse_bar=0.195,
        ood_corner_weymouth_rmse_bar=1.540,
        elapsed_h=4.25,
    )
    assert "[PI-GRU Stage-B | COMPLETED]" in completed_msg
    assert "test=0.142 bar (Weymouth=1.210)" in completed_msg
    assert "ood_corner_mhe=0.195 bar (Weymouth=1.540)" in completed_msg

    paused_msg = format_terminal_event(
        "pi_lstm",
        "Stage-B",
        "WATCHDOG_PAUSED",
        elapsed_h=10.52,
        resume_hint="re-push v2 to resume",
    )
    assert "[PI-LSTM Stage-B | WATCHDOG_PAUSED]" in paused_msg
    assert "elapsed=10.52h" in paused_msg

    err_msg = format_terminal_event(
        "transformer",
        "Stage-A",
        "ERROR",
        error=RuntimeError("first verbose line\nsecond detail\nCUDA out of memory"),
    )
    assert "[Transformer Stage-A | ERROR]" in err_msg
    assert "RuntimeError: CUDA out of memory" in err_msg
    assert "first verbose line" not in err_msg

    # 2. Mocked HTTP transport for BOTH ntfy.sh and Telegram Bot API
    captured_requests: List[Dict[str, Any]] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 10.0) -> _MockHTTPResponse:
        captured_requests.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": req.data.decode("utf-8") if isinstance(req.data, (bytes, bytearray)) else "",
                "timeout": timeout,
            }
        )
        return _MockHTTPResponse(status=200)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    notifier = TelemetryNotifier(
        enabled=True,
        ntfy_topic_url="https://ntfy.sh/pipetwin-test-topic",
        telegram_bot_token="123456:TEST_TOKEN",
        telegram_chat_id="987654321",
        async_heartbeats=False,
    )
    assert notifier.ntfy_enabled is True
    assert notifier.telegram_enabled is True

    notifier.send_session_start(
        "pi_gru", "Stage-B", kernel_slug="pipetwin-v4-1-train-pi-gru", gpus="2x Tesla T4"
    )
    notifier.send_stage_b_heartbeat(
        "pi_gru",
        20,
        80,
        val_rmse_bar=0.124,
        heavy_rmse_bar=0.148,
        linepack_rmse_t=138.4,
        j_hpo=0.312,
        sec_per_epoch=58.0,
        blocking=True,
    )
    notifier.send_completed(
        "pi_gru",
        "Stage-B",
        test_rmse_bar=0.142,
        test_weymouth_rmse_bar=1.210,
        ood_corner_rmse_bar=0.195,
        ood_corner_weymouth_rmse_bar=1.540,
    )
    notifier.send_error("pi_gru", "Stage-B", ValueError("synthetic failure"))

    # 4 events x 2 transports = 8 HTTP POSTs
    assert len(captured_requests) == 8
    ntfy_reqs = [r for r in captured_requests if r["url"] == "https://ntfy.sh/pipetwin-test-topic"]
    tg_reqs = [
        r
        for r in captured_requests
        if r["url"] == "https://api.telegram.org/bot123456:TEST_TOKEN/sendMessage"
    ]
    assert len(ntfy_reqs) == 4
    assert len(tg_reqs) == 4
    assert all(r["method"] == "POST" for r in captured_requests)
    assert any("[PI-GRU Stage-B | ep 020/080]" in r["body"] for r in ntfy_reqs)
    tg_payloads = [json.loads(r["body"]) for r in tg_reqs]
    assert all(p["chat_id"] == "987654321" for p in tg_payloads)
    assert any("[PI-GRU Stage-B | COMPLETED]" in p["text"] for p in tg_payloads)
    assert any("[PI-GRU Stage-B | ERROR]" in p["text"] for p in tg_payloads)

    # 3. Failure isolation on HTTP error + graceful degradation when Kaggle Secrets absent
    def _failing_urlopen(req: urllib.request.Request, timeout: float = 10.0) -> Any:
        raise urllib.error.URLError("simulated network outage")

    monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen)
    res_err = notifier.send_stage_b_heartbeat(
        "pi_gru", 25, 80, val_rmse_bar=0.111, blocking=True
    )
    assert res_err["transports"]["ntfy"]["status"] == "error"
    assert res_err["transports"]["telegram"]["status"] == "error"

    offline_notifier = TelemetryNotifier(enabled=True)
    assert offline_notifier.ntfy_enabled is False
    assert offline_notifier.telegram_enabled is False
    offline_rec = offline_notifier.send_session_start("pi_gru", "Stage-A")
    assert offline_rec["transports"]["stdout"]["status"] == "ok"

    # 4. 10.5 h WatchdogTimer standalone: below threshold -> False; >= 10.5 h -> flush + sync + WATCHDOG_PAUSED + SystemExit(0)
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    captured_requests.clear()

    default_wd = WatchdogTimer()
    assert default_wd.max_hours == pytest.approx(10.5)

    wd_work_dir = tmp_path / "wd_work"
    wd_runs = wd_work_dir / "runs"
    wd_runs.mkdir(parents=True, exist_ok=True)
    (wd_runs / "best_hparams.json").write_text('{"arch": "pi_gru"}\n', encoding="utf-8")

    mirror_spy = ArtifactMirror(arch="pi_gru", work_dir=wd_work_dir, enabled=True)
    sync_calls: List[str] = []
    orig_sync = mirror_spy.sync

    def _tracked_sync(reason: str = "checkpoint") -> Dict[str, Any]:
        sync_calls.append(reason)
        return orig_sync(reason=reason)

    monkeypatch.setattr(mirror_spy, "sync", _tracked_sync)

    t0 = 1_700_000_000.0
    wd = WatchdogTimer(max_hours=10.5, start_time=t0, clock=lambda: t0 + 10.0 * 3600.0)
    assert wd.check_and_pause(
        arch="pi_gru",
        stage="Stage-B",
        mirror=mirror_spy,
        telemetry=notifier,
        exit_process=True,
    ) is False
    assert sync_calls == []
    assert captured_requests == []

    flushed: List[str] = []
    wd_expired = WatchdogTimer(max_hours=10.5, start_time=t0, clock=lambda: t0 + 10.6 * 3600.0)
    with pytest.raises(SystemExit) as exc_info:
        wd_expired.check_and_pause(
            arch="pi_gru",
            stage="Stage-B",
            mirror=mirror_spy,
            telemetry=notifier,
            on_pause=lambda: flushed.append("flushed"),
            resume_hint="re-queue Stage-B v2",
            exit_process=True,
        )
    assert exc_info.value.code == 0, f"Expected SystemExit(0), got {exc_info.value.code!r}"
    assert flushed == ["flushed"]
    assert sync_calls == ["watchdog_paused"]
    assert len(captured_requests) == 2  # ntfy + telegram WATCHDOG_PAUSED alert
    assert any("WATCHDOG_PAUSED" in r["body"] for r in captured_requests)

    # 5. Watchdog triggered inside run_hpo_kernel & run_stage_b_kernel -> SystemExit(0) + sync + WATCHDOG_PAUSED
    proj_dir, pvt_path, _ = _resolve_or_build_projection(tmp_path)
    monkeypatch.setenv("PIPETWIN_PROJECTION_DIR", str(proj_dir))
    monkeypatch.setenv("PIPETWIN_PVT_PATH", str(pvt_path))
    monkeypatch.setenv("PIPETWIN_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.setenv("NTFY_TOPIC_URL", "https://ntfy.sh/pipetwin-wd-test")

    kernel_sync_reasons: List[str] = []
    orig_cls_sync = ArtifactMirror.sync

    def _spy_cls_sync(self: ArtifactMirror, reason: str = "checkpoint") -> Dict[str, Any]:
        kernel_sync_reasons.append(reason)
        return orig_cls_sync(self, reason=reason)

    monkeypatch.setattr(ArtifactMirror, "sync", _spy_cls_sync)

    captured_requests.clear()
    with pytest.raises(SystemExit) as hpo_wd_exc:
        run_hpo_kernel(
            arch="pi_gru",
            work_dir=tmp_path / "hpo_wd_work",
            input_root=tmp_path / "empty_in",
            n_trials=1,
            hpo_min_epochs=1,
            hpo_max_epochs=1,
            batch_size=8,
            num_workers=0,
            max_session_hours=10.5,
            session_start=time.time() - 10.6 * 3600.0,
            allow_cpu_fallback=True,
            enable_mirror=True,
            enable_telemetry=True,
        )
    assert hpo_wd_exc.value.code == 0
    assert "watchdog_paused" in kernel_sync_reasons
    assert any("WATCHDOG_PAUSED" in r["body"] for r in captured_requests)

    captured_requests.clear()
    kernel_sync_reasons.clear()
    with pytest.raises(SystemExit) as sb_wd_exc:
        run_stage_b_kernel(
            arch="pi_gru",
            work_dir=tmp_path / "sb_wd_work",
            input_root=tmp_path / "empty_in",
            hparams=_compact_cpu_hparams("pi_gru"),
            stage_b_epochs=2,
            batch_size=8,
            num_workers=0,
            max_session_hours=10.5,
            session_start=time.time() - 10.6 * 3600.0,
            allow_cpu_fallback=True,
            enable_mirror=True,
            enable_telemetry=True,
        )
    assert sb_wd_exc.value.code == 0
    assert "watchdog_paused" in kernel_sync_reasons
    assert any("WATCHDOG_PAUSED" in r["body"] for r in captured_requests)

    # Restore class sync & clean env
    monkeypatch.setattr(ArtifactMirror, "sync", orig_cls_sync)
    monkeypatch.delenv("NTFY_TOPIC_URL", raising=False)

    # 6. Layer-1 self-chaining persistence sync (including WAL DB merge + progress freshness guard)
    l1_input = tmp_path / "sim_kaggle_input"
    hpo_in_runs = l1_input / "pipetwin-v4-1-hpo-pi-gru" / "runs"
    hpo_in_runs.mkdir(parents=True, exist_ok=True)
    # Create a real SQLite WAL database with live WAL sidecar rows
    src_db = hpo_in_runs / "optuna_pi_gru.db"
    conn = sqlite3.connect(str(src_db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE trials (id INTEGER PRIMARY KEY, val REAL)")
    conn.execute("INSERT INTO trials (val) VALUES (0.321), (0.298)")
    conn.commit()
    conn.close()

    (hpo_in_runs / "best_hparams.json").write_text(
        json.dumps({"arch": "pi_gru", "n_complete": 4, "n_trials_total": 4, "hparams": {"lr": 1e-3}}),
        encoding="utf-8",
    )

    # Nested notebooks/<owner>/<slug>/runs checkpoint with older epoch (3)
    nested_runs = l1_input / "notebooks" / "testowner" / "pipetwin-v4-1-train-pi-gru" / "runs"
    nested_runs.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": 3, "best_val_j": 0.45}, nested_runs / "checkpoint_last.pt")
    (nested_runs / "metrics_history.json").write_text(
        json.dumps({"epochs": [1, 2, 3]}), encoding="utf-8"
    )

    l1_work = tmp_path / "l1_work"
    l1_runs = l1_work / "runs"
    l1_runs.mkdir(parents=True, exist_ok=True)
    # Pre-seed a NEWER local checkpoint_last.pt (epoch 7 > epoch 3) to verify progress guard!
    torch.save({"epoch": 7, "best_val_j": 0.25}, l1_runs / "checkpoint_last.pt")

    l1_res = sync_from_kernel_inputs(
        arch="pi_gru",
        work_dir=l1_work,
        input_root=l1_input,
        kernel_slug="pipetwin-v4-1-train-pi-gru",
    )
    assert "optuna_pi_gru.db" in l1_res["restored"]
    assert "best_hparams.json" in l1_res["restored"]
    assert "metrics_history.json" in l1_res["restored"]
    assert "checkpoint_last.pt" not in l1_res["restored"]
    assert "local_ahead" in l1_res["skipped"]["checkpoint_last.pt"]

    # Verify restored SQLite DB has both rows and preserved local epoch 7
    conn_dst = sqlite3.connect(str(l1_runs / "optuna_pi_gru.db"))
    try:
        n_rows = int(conn_dst.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
    finally:
        conn_dst.close()
    assert n_rows == 2
    local_ckpt = torch.load(l1_runs / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    assert int(local_ckpt["epoch"]) == 7

    # 7. Layer-2 ArtifactMirror: graceful offline no-op + mocked Kaggle CLI sync & restore
    noop_mirror = ArtifactMirror(arch="pi_gru", work_dir=l1_work, enabled=True)
    assert noop_mirror.kaggle_enabled is False
    assert noop_mirror.hf_enabled is False
    assert noop_mirror.restore()["status"] == "noop"
    assert noop_mirror.sync(reason="offline_noop")["status"] == "noop"

    # Mocked Kaggle CLI sync (version fails -> falls back to create) + restore
    cli_calls: List[List[str]] = []
    staged_meta_seen: List[Dict[str, Any]] = []

    def _fake_subprocess_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd_list = [str(c) for c in cmd]
        cli_calls.append(cmd_list)
        if len(cmd_list) >= 3 and cmd_list[1] == "datasets" and cmd_list[2] == "version":
            # Verify dataset-metadata.json was written cleanly into staging dir
            p_idx = cmd_list.index("-p")
            stage_dir = Path(cmd_list[p_idx + 1])
            meta_file = stage_dir / "dataset-metadata.json"
            assert meta_file.is_file()
            staged_meta_seen.append(json.loads(meta_file.read_text(encoding="utf-8")))
            return subprocess.CompletedProcess(cmd_list, returncode=1, stdout="", stderr="404 not found")
        if len(cmd_list) >= 3 and cmd_list[1] == "datasets" and cmd_list[2] == "create":
            return subprocess.CompletedProcess(cmd_list, returncode=0, stdout="created", stderr="")
        if len(cmd_list) >= 3 and cmd_list[1] == "datasets" and cmd_list[2] == "download":
            p_idx = cmd_list.index("-p")
            dl_dir = Path(cmd_list[p_idx + 1])
            (dl_dir / "metrics_history.json").write_text(
                json.dumps({"epochs": [1, 2, 3, 4, 5]}), encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd_list, returncode=0, stdout="downloaded", stderr="")
        return subprocess.CompletedProcess(cmd_list, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/kaggle" if name == "kaggle" else None)
    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)

    live_mirror = ArtifactMirror(
        arch="pi_gru",
        work_dir=l1_work,
        enabled=True,
        kaggle_username="testuser",
        kaggle_key="fake-api-key",
    )
    assert live_mirror.kaggle_enabled is True
    assert live_mirror.kaggle_dataset_id == "testuser/pipetwin-v4-1-artifacts-pi-gru"

    sync_out = live_mirror.sync(reason="unit_test_sync")
    assert sync_out["status"] == "ok"
    assert sync_out["backends"]["kaggle_dataset"]["action"] == "create"
    assert staged_meta_seen[0]["id"] == "testuser/pipetwin-v4-1-artifacts-pi-gru"
    assert staged_meta_seen[0]["isPrivate"] is True

    restore_out = live_mirror.restore()
    assert restore_out["status"] == "ok"
    assert "metrics_history.json" in restore_out["restored"]
    restored_hist = json.loads((l1_runs / "metrics_history.json").read_text(encoding="utf-8"))
    assert len(restored_hist["epochs"]) == 5

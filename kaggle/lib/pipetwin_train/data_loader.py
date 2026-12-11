"""PipeTwin-450 v4.1 PyTorch data loading, asset discovery, normalization, and DDP samplers.

Provides:
- Projection metadata & asset discovery (`discover_projection_assets`, `assert_projection_tree_ready`)
- Train-only 84-key `PipelineNormalizer` with overflow-safe float32 physical linepack scaling
- Deterministic class-stratified subsampling (`select_stratified_subset_indices`, `StratifiedSubsetSampler`)
- Streaming PyArrow `ParquetShardDataset` with deadlock-free DDP rank equalization
- High-RAM map-style `InMemoryTensorDataset` with vectorized `__getitems__` batch slicing
- Unified `make_dataloader` supporting single-GPU/CPU and 2x T4 `DistributedSampler` DDP
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, get_worker_info
from torch.utils.data.distributed import DistributedSampler


# ------------------------------------------------------------------------------
# Canonical PipeTwin-450 v4.1 Schema & Geometry Constants (Strict SI / bar)
# ------------------------------------------------------------------------------
ALL_EVAL_SPLITS: Tuple[str, ...] = (
    "val",
    "test",
    "ood_v4_0_amplitude",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)
EXPECTED_ALL_SPLITS: Tuple[str, ...] = ("train", *ALL_EVAL_SPLITS)
WINDOW_CLASSES: Tuple[str, ...] = ("steady_state", "mild_transient", "heavy_transient")

N_NODES: int = 40
N_INTERIOR_MODES: int = 38
N_SEGMENTS: int = 39
LOOKBACK_L_H: int = 13
FORECAST_L_F: int = 168

MODE_PSI_COLUMNS: Tuple[str, ...] = tuple(f"mode_psi_{m:02d}" for m in range(N_INTERIOR_MODES))
DELTA_F_SEG_COLUMNS: Tuple[str, ...] = tuple(f"delta_F_seg_{j:02d}" for j in range(N_SEGMENTS))

EXPECTED_NORM_KEYS = frozenset(
    (
        "X_hist",
        "P_0_ends",
        "U_fut",
        "P_ends_fut",
        "mode_dP_bar",
        *MODE_PSI_COLUMNS,
        *DELTA_F_SEG_COLUMNS,
        "m0_eos",
        "linepack_kg",
    )
)

# Uniform prior moments over Omega = [0.60, 1.60] x [0.80, 1.15] x [-1.50, 3.00]
THETA_PRIOR_MEAN: Tuple[float, float, float] = (1.10, 0.975, 0.75)
THETA_PRIOR_STD: Tuple[float, float, float] = (0.28867513, 0.10103630, 1.29903811)
THETA_BOUNDS: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
    (0.60, 1.60),
    (0.80, 1.15),
    (-1.50, 3.00),
)

# Embedded PipeTwin-450 trunkline geometry & 40-node PCHIP temperature shape (self-contained)
PIPELINE_LENGTH_M: float = 450_085.0
PIPELINE_DIAMETER_M: float = 1.2192
PIPELINE_ROUGHNESS_M: float = 7.47e-5
PIPELINE_GRAVITY_M_S2: float = 9.80665
PCHIP_F_SHAPE_40: Tuple[float, ...] = (
    0.0,
    0.048276749695162,
    0.098014284914669,
    0.149162774664536,
    0.202578581918233,
    0.258617478337115,
    0.313920813324712,
    0.365725832702813,
    0.416578730871962,
    0.46411705834939,
    0.504623525033466,
    0.538464941366484,
    0.568408540644695,
    0.596180512863034,
    0.623760738753438,
    0.650615463567171,
    0.673610977360007,
    0.690048449090405,
    0.702094395636093,
    0.712471996324877,
    0.723486647994399,
    0.735985924848393,
    0.748308618677941,
    0.758578395981461,
    0.766110161432625,
    0.772343304089269,
    0.778243443874356,
    0.784470285783194,
    0.790159046827865,
    0.796359591515102,
    0.804524054928246,
    0.818613002733494,
    0.837007038084679,
    0.853992291014948,
    0.865564917853156,
    0.874936397516554,
    0.887044192784839,
    0.909096546022597,
    0.949079814168571,
    1.0,
)

_SLAB_ARRAY_KEYS: Tuple[str, ...] = (
    "X_hist",
    "P_0_ends",
    "U_fut",
    "theta",
    "P_ends_fut",
    "mode_dP_bar",
    "mode_psi",
    "delta_F_seg",
    "m0_eos",
    "linepack_kg",
    "a_tau",
    "t0_s",
)

_SHARD_READ_COLUMNS: Tuple[str, ...] = (
    "X_hist",
    "P_0_ends",
    "U_fut",
    "P_ends_fut",
    "mode_dP_bar",
    *MODE_PSI_COLUMNS,
    *DELTA_F_SEG_COLUMNS,
    "m0_eos",
    "linepack_kg",
    "scenario_id",
    "t0_s",
    "a_tau",
    "window_class",
    "alpha_eps",
    "k_c",
    "eps_drift_kg_s",
)


# ------------------------------------------------------------------------------
# Low-Level PyArrow & Cryptographic Utilities
# ------------------------------------------------------------------------------
def fsl_float32_zerocopy(arr: np.ndarray, width: int) -> pa.FixedSizeListArray:
    """Wrap a contiguous float32 array in a PyArrow FixedSizeListArray with zero null-scan copy."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    child = pa.Array.from_buffers(pa.float32(), flat.size, [None, pa.py_buffer(flat)])
    return pa.FixedSizeListArray.from_arrays(child, int(width))


_fsl_float32_zerocopy = fsl_float32_zerocopy


def sha256_file(path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------
# Projection Metadata & Asset Discovery
# ------------------------------------------------------------------------------
def _is_projection_dir(candidate: Path) -> bool:
    return (
        candidate.is_dir()
        and (candidate / "shards").is_dir()
        and (candidate / "normalization.json").is_file()
        and (candidate / "modal_basis.npz").is_file()
    )


def assert_projection_tree_ready(
    projection_dir: Union[str, Path],
    *,
    required_splits: Sequence[str] = ("train",),
) -> Tuple[str, ...]:
    """Validate projection directory layout and return sorted available split names."""
    proj_res = Path(projection_dir).resolve()
    for req_file in ("normalization.json", "modal_basis.npz"):
        req_path = proj_res / req_file
        if not req_path.is_file():
            raise FileNotFoundError(f"Projection missing required file {req_file}: {req_path}")
    shards_root = proj_res / "shards"
    if not shards_root.is_dir():
        raise FileNotFoundError(f"Projection missing shards/ directory: {shards_root}")

    available: List[str] = []
    for child in sorted(shards_root.iterdir()):
        if child.is_dir() and any(child.glob("shard_*.parquet")):
            available.append(child.name)

    for split in required_splits:
        sp_dir = shards_root / str(split)
        if not list(sp_dir.glob("shard_*.parquet")):
            raise FileNotFoundError(f"Missing Parquet shards for split {split!r} under {sp_dir}")
    return tuple(available)


def _find_projection_dirs(search_root: Path) -> List[Path]:
    """Locate projection directories under `search_root` up to depth 2."""
    if not search_root.is_dir():
        return []
    found: List[Path] = []
    if _is_projection_dir(search_root):
        found.append(search_root)
    for child in sorted(search_root.iterdir()):
        if not child.is_dir():
            continue
        if _is_projection_dir(child):
            found.append(child)
            continue
        for grand in sorted(child.iterdir()):
            if grand.is_dir() and _is_projection_dir(grand):
                found.append(grand)
    return found


def _select_best_projection_dir(candidates: Sequence[Path], projection_tag: Optional[str]) -> Path:
    if not candidates:
        raise FileNotFoundError("No projection directory containing shards/, normalization.json, and modal_basis.npz found.")
    if len(candidates) == 1 or not projection_tag:
        return candidates[0].resolve()
    tag_l = str(projection_tag).strip().lower()
    for cand in candidates:
        if tag_l in cand.name.lower():
            return cand.resolve()
        card_path = cand / "prepare_card.json"
        if card_path.is_file():
            try:
                card = json.loads(card_path.read_text(encoding="utf-8"))
                if str(card.get("projection_tag", "")).strip().lower() == tag_l:
                    return cand.resolve()
            except Exception:
                pass
    return candidates[0].resolve()


def _find_pvt_in_dirs(dirs: Sequence[Path], preferred_filename: Optional[str] = None) -> Optional[Path]:
    seen: set[Path] = set()
    ordered_dirs: List[Path] = []
    for d in dirs:
        try:
            dr = d.resolve()
        except OSError:
            continue
        if dr not in seen and dr.is_dir():
            seen.add(dr)
            ordered_dirs.append(dr)

    if preferred_filename:
        for d in ordered_dirs:
            cand = d / preferred_filename
            if cand.is_file():
                return cand.resolve()

    for pattern in ("gerg2008_pvt_50x50_*.npz", "gerg2008_pvt*.npz"):
        for d in ordered_dirs:
            matches = sorted(d.glob(pattern))
            if matches:
                return matches[0].resolve()
    return None


def discover_projection_assets(
    data_root: Optional[Union[str, Path]] = None,
    *,
    projection_dir: Optional[Union[str, Path]] = None,
    pvt_path: Optional[Union[str, Path]] = None,
    projection_tag: Optional[str] = None,
    input_root: Optional[Union[str, Path]] = None,
    dataset_slug: Optional[str] = None,
    require_all_splits: bool = False,
) -> Dict[str, Any]:
    """Discover PipeTwin-450 Phase-2 projection directory, shards, metadata, and GERG-2008 PVT asset.

    Resolution priority:
    1. Explicit `projection_dir` / `pvt_path` keyword arguments.
    2. Environment variables (`PIPETWIN_PROJECTION_DIR`, `PIPETWIN_PVT_PATH`, `PIPETWIN_DATA_DIR`,
       `PIPETWIN_INPUT_ROOT`, `PIPETWIN_PROJECTION_TAG`).
    3. Kaggle mounted dataset under `<input_root>/<dataset_slug>` (defaults to
       `/kaggle/input/pipetwin-v4-1-prod8k-scada`, or `...-clean` when `projection_tag` includes `clean`).
    """
    eff_tag = (
        str(projection_tag).strip()
        if projection_tag is not None and str(projection_tag).strip()
        else os.environ.get("PIPETWIN_PROJECTION_TAG", "").strip() or None
    )
    eff_input_root = Path(
        input_root if input_root is not None else os.environ.get("PIPETWIN_INPUT_ROOT", "/kaggle/input")
    )
    if dataset_slug:
        eff_slug = str(dataset_slug).strip()
    else:
        eff_slug = (
            "pipetwin-v4-1-prod8k-clean"
            if eff_tag is not None and "clean" in eff_tag.lower()
            else "pipetwin-v4-1-prod8k-scada"
        )

    env_proj = os.environ.get("PIPETWIN_PROJECTION_DIR", "").strip()
    env_data = os.environ.get("PIPETWIN_DATA_DIR", "").strip()
    env_pvt = os.environ.get("PIPETWIN_PVT_PATH", "").strip()

    search_roots: List[Path] = []
    if data_root is not None:
        search_roots.append(Path(data_root))
    if env_data:
        search_roots.append(Path(env_data))
    search_roots.append(eff_input_root / eff_slug)
    datasets_dir = eff_input_root / "datasets"
    if datasets_dir.is_dir():
        for owner_slug in sorted(datasets_dir.glob(f"*/{eff_slug}")):
            if owner_slug.is_dir():
                search_roots.append(owner_slug)

    resolved_proj: Optional[Path] = None
    if projection_dir is not None:
        resolved_proj = Path(projection_dir).resolve()
    elif env_proj:
        resolved_proj = Path(env_proj).resolve()
    else:
        for root in search_roots:
            cands = _find_projection_dirs(root)
            if cands:
                resolved_proj = _select_best_projection_dir(cands, eff_tag)
                break

    if resolved_proj is None or not resolved_proj.is_dir():
        raise FileNotFoundError(
            f"Could not discover PipeTwin-450 projection directory. Searched roots: "
            f"{[str(r) for r in search_roots]}. Pass projection_dir/data_root or set "
            "PIPETWIN_PROJECTION_DIR / PIPETWIN_DATA_DIR."
        )

    req_splits = EXPECTED_ALL_SPLITS if require_all_splits else ("train",)
    available_splits = assert_projection_tree_ready(resolved_proj, required_splits=req_splits)

    # Locate optional handoff manifest to read expected normalization SHA-256 and PVT filename
    manifest_path: Optional[Path] = None
    manifest_data: Optional[Dict[str, Any]] = None
    manifest_candidates = [
        resolved_proj / "prod8k_handoff_manifest.json",
        resolved_proj.parent / "prod8k_handoff_manifest.json",
        *[r / "prod8k_handoff_manifest.json" for r in search_roots],
    ]
    for mc in manifest_candidates:
        if mc.is_file():
            manifest_path = mc.resolve()
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest_data = None
            break

    expected_norm_sha: Optional[str] = None
    preferred_pvt_name: Optional[str] = None
    if isinstance(manifest_data, dict):
        if manifest_data.get("pvt_filename"):
            preferred_pvt_name = str(manifest_data["pvt_filename"])
        for _k, entry in (manifest_data.get("projections") or {}).items():
            if not isinstance(entry, dict):
                continue
            if entry.get("projection_dir_name") == resolved_proj.name or (
                eff_tag is not None and entry.get("projection_tag") == eff_tag
            ):
                if entry.get("normalization_sha256"):
                    expected_norm_sha = str(entry["normalization_sha256"])
                break

    # Resolve GERG-2008 PVT lookup table
    resolved_pvt: Optional[Path] = None
    if pvt_path is not None:
        resolved_pvt = Path(pvt_path).resolve()
        if not resolved_pvt.is_file():
            raise FileNotFoundError(f"PVT table not found at explicit pvt_path: {resolved_pvt}")
    elif env_pvt:
        resolved_pvt = Path(env_pvt).resolve()
        if not resolved_pvt.is_file():
            raise FileNotFoundError(f"PVT table not found at PIPETWIN_PVT_PATH: {resolved_pvt}")
    else:
        pvt_dirs: List[Path] = [
            resolved_proj,
            resolved_proj.parent,
            resolved_proj.parent / "assets_lock",
            *search_roots,
            *[r / "assets_lock" for r in search_roots],
            resolved_proj.parent.parent / "physics_pool_prod" / "assets_lock",
            resolved_proj.parent.parent / "physics_pool" / "assets_lock",
        ]
        if manifest_path is not None:
            pvt_dirs.insert(0, manifest_path.parent)
        resolved_pvt = _find_pvt_in_dirs(pvt_dirs, preferred_filename=preferred_pvt_name)

    if resolved_pvt is None or not resolved_pvt.is_file():
        raise FileNotFoundError(
            f"Could not locate gerg2008_pvt_50x50_*.npz alongside projection {resolved_proj}. "
            "Pass pvt_path explicitly or set PIPETWIN_PVT_PATH."
        )

    prepare_card = resolved_proj / "prepare_card.json"
    qa_report = resolved_proj / "qa_report.json"

    return {
        "projection_dir": resolved_proj,
        "shards_dir": (resolved_proj / "shards").resolve(),
        "normalization_path": (resolved_proj / "normalization.json").resolve(),
        "modal_basis_path": (resolved_proj / "modal_basis.npz").resolve(),
        "pvt_path": resolved_pvt,
        "prepare_card_path": prepare_card.resolve() if prepare_card.is_file() else None,
        "qa_report_path": qa_report.resolve() if qa_report.is_file() else None,
        "handoff_manifest_path": manifest_path,
        "expected_norm_sha256": expected_norm_sha,
        "available_splits": available_splits,
    }


# ------------------------------------------------------------------------------
# Train-Only 84-Key PipelineNormalizer
# ------------------------------------------------------------------------------
class PipelineNormalizer(nn.Module):
    """GPU-resident feature normalizer verified against train-only 84-key normalization.json."""

    def __init__(
        self,
        stats: Dict[str, Any],
        *,
        norm_sha256: str = "",
        source_split: str = "train",
        n_train_windows: int = 0,
        theta_mean: Sequence[float] = THETA_PRIOR_MEAN,
        theta_std: Sequence[float] = THETA_PRIOR_STD,
    ) -> None:
        super().__init__()
        self.norm_sha256 = str(norm_sha256)
        self.source_split = str(source_split)
        self.n_train_windows = int(n_train_windows)

        def _vec(key: str) -> Tuple[torch.Tensor, torch.Tensor]:
            e = stats[key]
            return (
                torch.tensor(e["mean"], dtype=torch.float32),
                torch.tensor(e["std"], dtype=torch.float32),
            )

        def _scl(key: str) -> Tuple[torch.Tensor, torch.Tensor]:
            e = stats[key]
            return (
                torch.tensor([float(e["mean"])], dtype=torch.float32),
                torch.tensor([float(e["std"])], dtype=torch.float32),
            )

        xm, xs = _vec("X_hist")
        p0m, p0s = _vec("P_0_ends")
        um, us = _vec("U_fut")
        pem, pes = _vec("P_ends_fut")
        dpm, dps = _scl("mode_dP_bar")
        m0m, m0s = _scl("m0_eos")
        lpm, lps = _scl("linepack_kg")

        psi_m = torch.tensor(
            [float(stats[c]["mean"]) for c in MODE_PSI_COLUMNS], dtype=torch.float32
        )
        psi_s = torch.tensor(
            [float(stats[c]["std"]) for c in MODE_PSI_COLUMNS], dtype=torch.float32
        )
        df_m = torch.tensor(
            [float(stats[c]["mean"]) for c in DELTA_F_SEG_COLUMNS], dtype=torch.float32
        )
        df_s = torch.tensor(
            [float(stats[c]["std"]) for c in DELTA_F_SEG_COLUMNS], dtype=torch.float32
        )

        self.register_buffer("x_hist_mean", xm)
        self.register_buffer("x_hist_std", xs)
        self.register_buffer("p0_mean", p0m)
        self.register_buffer("p0_std", p0s)
        self.register_buffer("u_fut_mean", um)
        self.register_buffer("u_fut_std", us)
        self.register_buffer("p_ends_mean", pem)
        self.register_buffer("p_ends_std", pes)
        self.register_buffer("mode_dp_mean", dpm)
        self.register_buffer("mode_dp_std", dps)
        self.register_buffer("mode_psi_mean", psi_m)
        self.register_buffer("mode_psi_std", psi_s)
        self.register_buffer("delta_f_mean", df_m)
        self.register_buffer("delta_f_std", df_s)
        self.register_buffer("m0_mean", m0m)
        self.register_buffer("m0_std", m0s)
        self.register_buffer("lp_mean", lpm)
        self.register_buffer("lp_std", lps)
        self.register_buffer("theta_mean", torch.tensor(list(theta_mean), dtype=torch.float32))
        self.register_buffer("theta_std", torch.tensor(list(theta_std), dtype=torch.float32))

    @classmethod
    def from_json(
        cls,
        norm_path: Union[str, Path],
        expected_sha256: Optional[str] = None,
        min_std: float = 1.0e-6,
        *,
        verbose: bool = True,
    ) -> "PipelineNormalizer":
        path = Path(norm_path)
        if not path.is_file():
            raise FileNotFoundError(f"normalization.json not found: {path}")
        actual_sha = sha256_file(path)
        if expected_sha256 is not None and actual_sha != str(expected_sha256):
            raise RuntimeError(
                f"normalization.json SHA-256 mismatch: got {actual_sha}, expected {expected_sha256}"
            )

        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("source_split") != "train":
            raise AssertionError(
                f"Gate C.3 violation: normalization.source_split={payload.get('source_split')!r}, expected 'train'"
            )
        stats = payload.get("stats") or {}
        actual_keys = set(stats.keys())
        if actual_keys != set(EXPECTED_NORM_KEYS):
            missing = sorted(set(EXPECTED_NORM_KEYS) - actual_keys)
            extra = sorted(actual_keys - set(EXPECTED_NORM_KEYS))
            raise AssertionError(
                f"Gate C.3 84-key bijection failed: missing={missing[:8]}, extra={extra[:8]}"
            )

        global_min_std = float("inf")
        for key, entry in stats.items():
            means = np.atleast_1d(np.asarray(entry["mean"], dtype=np.float64))
            stds = np.atleast_1d(np.asarray(entry["std"], dtype=np.float64))
            if not np.all(np.isfinite(means)) or not np.all(np.isfinite(stds)):
                raise ValueError(f"Non-finite normalization statistics in {key!r}")
            k_min = float(np.min(stds))
            global_min_std = min(global_min_std, k_min)
            if k_min <= float(min_std):
                raise ValueError(
                    f"Gate C.3 failure: {key!r} std={k_min:.3e} <= {min_std:.1e}"
                )

        if verbose:
            print(
                f"[NORM BIJECTION OK] source_split=train | keys=84/84 | "
                f"min_std={global_min_std:.3e} | sha256={actual_sha[:16]}..."
            )
        return cls(
            stats,
            norm_sha256=actual_sha,
            source_split=str(payload["source_split"]),
            n_train_windows=int(payload.get("n_train_windows", 0)),
        )

    @staticmethod
    def _norm(
        x: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        force_fp32: bool = False,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            m = mean.to(dtype=torch.float32, device=x.device)
            s = std.to(dtype=torch.float32, device=x.device)
            out = (x.float() - m) / s
        return out if force_fp32 else out.to(dtype=x.dtype)

    @staticmethod
    def _denorm(
        x_n: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        force_fp32: bool = False,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_n.device.type, enabled=False):
            m = mean.to(dtype=torch.float32, device=x_n.device)
            s = std.to(dtype=torch.float32, device=x_n.device)
            out = x_n.float() * s + m
        return out if force_fp32 else out.to(dtype=x_n.dtype)

    def norm_x_hist(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x, self.x_hist_mean, self.x_hist_std)

    def denorm_x_hist(self, x_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(x_n, self.x_hist_mean, self.x_hist_std)

    def norm_p0_ends(self, p0: torch.Tensor) -> torch.Tensor:
        return self._norm(p0, self.p0_mean, self.p0_std)

    def denorm_p0_ends(self, p0_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(p0_n, self.p0_mean, self.p0_std)

    def norm_p_ends(self, p_ends: torch.Tensor) -> torch.Tensor:
        return self._norm(p_ends, self.p_ends_mean, self.p_ends_std)

    def denorm_p_ends(self, p_ends_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(p_ends_n, self.p_ends_mean, self.p_ends_std)

    def norm_u_fut(self, u: torch.Tensor) -> torch.Tensor:
        return self._norm(u, self.u_fut_mean, self.u_fut_std)

    def denorm_u_fut(self, u_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(u_n, self.u_fut_mean, self.u_fut_std)

    def norm_theta(self, theta: torch.Tensor) -> torch.Tensor:
        return self._norm(theta, self.theta_mean, self.theta_std)

    def denorm_theta(self, theta_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(theta_n, self.theta_mean, self.theta_std)

    def norm_mode_psi(self, mode_psi: torch.Tensor) -> torch.Tensor:
        return self._norm(mode_psi, self.mode_psi_mean, self.mode_psi_std)

    def denorm_mode_psi(self, mode_psi_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(mode_psi_n, self.mode_psi_mean, self.mode_psi_std)

    def norm_delta_f(self, delta_f: torch.Tensor) -> torch.Tensor:
        return self._norm(delta_f, self.delta_f_mean, self.delta_f_std)

    def denorm_delta_f(self, delta_f_n: torch.Tensor) -> torch.Tensor:
        return self._denorm(delta_f_n, self.delta_f_mean, self.delta_f_std)

    def norm_linepack(self, lp: torch.Tensor) -> torch.Tensor:
        # Linepack is ~2.7e7 kg (> float16 max 65504); always compute and return float32.
        return self._norm(lp, self.lp_mean, self.lp_std, force_fp32=True)

    def denorm_linepack(self, lp_n: torch.Tensor) -> torch.Tensor:
        # Physical linepack (~2.7e7 kg) overflows float16; always compute and return float32.
        return self._denorm(lp_n, self.lp_mean, self.lp_std, force_fp32=True)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "norm_sha256": self.norm_sha256,
            "source_split": self.source_split,
            "n_train_windows": self.n_train_windows,
            "theta_mean": self.theta_mean.detach().cpu().tolist(),
            "theta_std": self.theta_std.detach().cpu().tolist(),
            "theta_bounds": [list(b) for b in THETA_BOUNDS],
            "x_hist_mean": self.x_hist_mean.detach().cpu().tolist(),
            "x_hist_std": self.x_hist_std.detach().cpu().tolist(),
            "u_fut_mean": self.u_fut_mean.detach().cpu().tolist(),
            "u_fut_std": self.u_fut_std.detach().cpu().tolist(),
            "lp_mean": self.lp_mean.detach().cpu().tolist(),
            "lp_std": self.lp_std.detach().cpu().tolist(),
        }


# ------------------------------------------------------------------------------
# Deterministic Class-Stratified Subsampling & Row-Group Shuffling
# ------------------------------------------------------------------------------
def select_stratified_subset_indices(
    window_classes: Sequence[str],
    fraction: float,
    seed: int = 20261205,
) -> np.ndarray:
    """Return sorted deterministic class-stratified row indices for `fraction` in (0, 1]."""
    n_total = len(window_classes)
    frac = float(fraction)
    if frac <= 0.0 or frac > 1.0:
        raise ValueError(f"subset_fraction must be in (0.0, 1.0], got {fraction}")
    if frac >= 1.0 - 1.0e-12 or n_total == 0:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    by_class: Dict[str, List[int]] = {}
    for idx, cls_val in enumerate(window_classes):
        by_class.setdefault(str(cls_val), []).append(idx)

    selected: List[np.ndarray] = []
    for cls_name in sorted(by_class.keys()):
        cls_indices = np.asarray(by_class[cls_name], dtype=np.int64)
        k_keep = max(1, int(round(frac * float(cls_indices.size))))
        k_keep = min(k_keep, int(cls_indices.size))
        chosen = rng.choice(cls_indices, size=k_keep, replace=False)
        selected.append(chosen)

    merged = np.concatenate(selected, axis=0)
    merged.sort()
    return merged


class StratifiedSubsetSampler(Sampler[int]):
    """Deterministic class-stratified PyTorch Sampler with optional DDP rank partitioning."""

    def __init__(
        self,
        window_classes: Sequence[str],
        fraction: float = 1.0,
        *,
        shuffle: bool = True,
        seed: int = 20261205,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
    ) -> None:
        self.fraction = float(fraction)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.drop_last = bool(drop_last)
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank={self.rank} must satisfy 0 <= rank < world_size={self.world_size}")

        self.indices: np.ndarray = select_stratified_subset_indices(
            window_classes, self.fraction, seed=self.seed
        )
        n = int(self.indices.size)
        if self.world_size == 1:
            self.num_samples = n
            self.total_size = n
        elif self.drop_last and n % self.world_size != 0:
            self.num_samples = n // self.world_size
            self.total_size = self.num_samples * self.world_size
        else:
            self.num_samples = int(math.ceil(n / float(self.world_size)))
            self.total_size = self.num_samples * self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            rng = np.random.default_rng(self.seed + 1009 * self.epoch)
            order = self.indices[rng.permutation(self.indices.size)].tolist()
        else:
            order = self.indices.tolist()

        if self.world_size == 1:
            return iter(order)

        if not self.drop_last:
            pad = self.total_size - len(order)
            if pad > 0 and order:
                order = order + order[:pad]
        else:
            order = order[: self.total_size]
        return iter(order[self.rank : self.total_size : self.world_size])

    def __len__(self) -> int:
        return self.num_samples


class FileLocalShuffleSampler:
    """Deterministic shard-level + internal row-group-level order generator with DDP support."""

    def __init__(
        self,
        shard_rg_counts: Sequence[Tuple[str, int]],
        *,
        shuffle: bool = True,
        seed: int = 20261205,
    ) -> None:
        self.shard_rg_counts: List[Tuple[str, int]] = [(str(p), int(n)) for p, n in shard_rg_counts]
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

    def full_schedule(self, epoch: int = 0) -> List[Tuple[str, int]]:
        """Return full deterministic `(shard_path, rg_idx)` sequence for `epoch`."""
        if not self.shuffle:
            return [
                (sp, rg_i)
                for sp, n_rg in self.shard_rg_counts
                for rg_i in range(n_rg)
            ]
        rng = np.random.default_rng(self.seed + 1009 * int(epoch))
        shard_order = rng.permutation(len(self.shard_rg_counts))
        schedule: List[Tuple[str, int]] = []
        for s_idx in shard_order.tolist():
            sp, n_rg = self.shard_rg_counts[s_idx]
            rg_order = rng.permutation(n_rg)
            for rg_i in rg_order.tolist():
                schedule.append((sp, rg_i))
        return schedule

    def plan_row_groups(
        self,
        epoch: int = 0,
        worker_id: int = 0,
        num_workers: int = 1,
        rank: int = 0,
        world_size: int = 1,
    ) -> List[Tuple[str, int]]:
        """Return ordered `(shard_path, rg_idx)` schedule partitioned across DDP ranks and workers."""
        schedule = self.full_schedule(epoch=epoch)
        if world_size > 1:
            schedule = schedule[rank::world_size]
        if num_workers <= 1:
            return schedule
        return schedule[worker_id::num_workers]


# ------------------------------------------------------------------------------
# PyArrow Decoding Helpers
# ------------------------------------------------------------------------------
def _col_fsl_to_np(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
    return arr.values.to_numpy(zero_copy_only=False)


def _col_prim_to_np(col: pa.ChunkedArray) -> np.ndarray:
    arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
    return arr.to_numpy(zero_copy_only=False)


def _decode_row_group_slab(
    rg: pa.Table,
    *,
    L_H: int = LOOKBACK_L_H,
    L_F: int = FORECAST_L_F,
) -> Dict[str, Any]:
    """Decode one PyArrow row group into contiguous float32 NumPy slabs."""
    n_rows = int(rg.num_rows)

    x_hist = np.array(_col_fsl_to_np(rg.column("X_hist")), dtype=np.float32, copy=True).reshape(n_rows, L_H, 6)
    p0_ends = np.array(_col_fsl_to_np(rg.column("P_0_ends")), dtype=np.float32, copy=True).reshape(n_rows, 2)
    u_fut = np.array(_col_fsl_to_np(rg.column("U_fut")), dtype=np.float32, copy=True).reshape(n_rows, L_F, 4)
    p_ends_fut = np.array(_col_fsl_to_np(rg.column("P_ends_fut")), dtype=np.float32, copy=True).reshape(n_rows, L_F, 2)
    mode_dp = np.array(_col_fsl_to_np(rg.column("mode_dP_bar")), dtype=np.float32, copy=True).reshape(n_rows, L_F, 1)

    mode_psi = np.stack(
        [_col_fsl_to_np(rg.column(c)).reshape(n_rows, L_F) for c in MODE_PSI_COLUMNS],
        axis=-1,
    ).astype(np.float32, copy=False)
    mode_psi = np.ascontiguousarray(mode_psi, dtype=np.float32)

    delta_f = np.stack(
        [_col_fsl_to_np(rg.column(c)).reshape(n_rows, L_F) for c in DELTA_F_SEG_COLUMNS],
        axis=-1,
    ).astype(np.float32, copy=False)
    delta_f = np.ascontiguousarray(delta_f, dtype=np.float32)

    m0_eos = np.array(_col_prim_to_np(rg.column("m0_eos")), dtype=np.float32, copy=True).reshape(n_rows, 1)
    linepack_kg = np.array(_col_fsl_to_np(rg.column("linepack_kg")), dtype=np.float32, copy=True).reshape(n_rows, L_F, 1)

    alpha_eps = _col_prim_to_np(rg.column("alpha_eps")).astype(np.float32, copy=False)
    k_c = _col_prim_to_np(rg.column("k_c")).astype(np.float32, copy=False)
    eps_drift = _col_prim_to_np(rg.column("eps_drift_kg_s")).astype(np.float32, copy=False)
    theta = np.ascontiguousarray(np.stack([alpha_eps, k_c, eps_drift], axis=-1), dtype=np.float32)

    a_tau = np.array(_col_prim_to_np(rg.column("a_tau")), dtype=np.float64, copy=True)
    t0_s = np.array(_col_prim_to_np(rg.column("t0_s")), dtype=np.int32, copy=True)
    scenario_id = rg.column("scenario_id").to_pylist()
    window_class = rg.column("window_class").to_pylist()

    return {
        "n_rows": n_rows,
        "X_hist": x_hist,
        "P_0_ends": p0_ends,
        "U_fut": u_fut,
        "theta": theta,
        "P_ends_fut": p_ends_fut,
        "mode_dP_bar": mode_dp,
        "mode_psi": mode_psi,
        "delta_F_seg": delta_f,
        "m0_eos": m0_eos,
        "linepack_kg": linepack_kg,
        "a_tau": a_tau,
        "t0_s": t0_s,
        "scenario_id": scenario_id,
        "window_class": window_class,
    }


# ------------------------------------------------------------------------------
# Streaming PyArrow Dataset (Low-RAM / Multi-Worker / DDP-Safe)
# ------------------------------------------------------------------------------
class ParquetShardDataset(IterableDataset):
    """Streaming PyArrow IterableDataset reading one row group at a time with local shuffling.

    - Never loads the full dataset into RAM (safe for 2x T4 workers and CPU dry runs).
    - Uses FileLocalShuffleSampler for deterministic shard + row-group shuffling per epoch.
    - Supports deterministic class-stratified `subset_fraction` (e.g., 0.50 for Stage-A HPO).
    - Supports DDP (`world_size > 1`) with deterministic rank-equalized yield caps so all ranks
      execute the exact same number of batches without NCCL all-reduce deadlocks.
    - Shares `epoch` via shared-memory tensor so `set_epoch()` updates persistent workers live.
    """

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        *,
        shuffle: bool = True,
        buffer_size: int = 4096,
        seed: int = 20261205,
        epoch: int = 0,
        subset_fraction: float = 1.0,
        rank: int = 0,
        world_size: int = 1,
        equalize_ranks: bool = True,
    ) -> None:
        super().__init__()
        self.shard_paths: List[str] = [str(Path(p)) for p in sorted(shard_paths)]
        if not self.shard_paths:
            raise ValueError("ParquetShardDataset requires at least one shard file.")
        self.shuffle = bool(shuffle)
        self.buffer_size = max(1, int(buffer_size))
        self.seed = int(seed)
        self.subset_fraction = float(subset_fraction)
        if self.subset_fraction <= 0.0 or self.subset_fraction > 1.0:
            raise ValueError(f"subset_fraction must be in (0.0, 1.0], got {subset_fraction}")
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.equalize_ranks = bool(equalize_ranks)
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank={self.rank} must satisfy 0 <= rank < world_size={self.world_size}")

        self._epoch_tensor = torch.tensor([int(epoch)], dtype=torch.int64).share_memory_()

        shard_rg_counts: List[Tuple[str, int]] = []
        rg_spans: List[Tuple[str, int, int, int]] = []
        self._rg_row_counts: Dict[Tuple[str, int], int] = {}
        total_rows = 0
        self.L_H = LOOKBACK_L_H
        self.L_F = FORECAST_L_F
        need_stratify = self.subset_fraction < 1.0 - 1.0e-12
        all_window_classes: List[str] = []

        for idx, sp in enumerate(self.shard_paths):
            pf = pq.ParquetFile(sp)
            if idx == 0:
                meta = pf.schema_arrow.metadata or {}
                self.L_H = int(meta.get(b"sml.lookback_lh", b"13").decode("utf-8"))
                self.L_F = int(meta.get(b"sml.forecast_lf", b"168").decode("utf-8"))
            n_rg = int(pf.num_row_groups)
            shard_rg_counts.append((sp, n_rg))
            if need_stratify:
                for rg_i in range(n_rg):
                    rg_wc = pf.read_row_group(
                        rg_i, columns=["window_class"], use_threads=False
                    ).column("window_class").to_pylist()
                    n_r = len(rg_wc)
                    rg_spans.append((sp, rg_i, total_rows, total_rows + n_r))
                    all_window_classes.extend(str(w) for w in rg_wc)
                    total_rows += n_r
            else:
                for rg_i in range(n_rg):
                    n_r = int(pf.metadata.row_group(rg_i).num_rows)
                    self._rg_row_counts[(sp, rg_i)] = n_r
                    total_rows += n_r

        self._rg_local_indices: Optional[Dict[Tuple[str, int], np.ndarray]] = None
        if need_stratify:
            keep_global = select_stratified_subset_indices(
                all_window_classes, self.subset_fraction, seed=self.seed
            )
            self._rg_local_indices = {}
            for sp, rg_i, start_g, end_g in rg_spans:
                lo = int(np.searchsorted(keep_global, start_g, side="left"))
                hi = int(np.searchsorted(keep_global, end_g, side="left"))
                if hi > lo:
                    local = (keep_global[lo:hi] - start_g).astype(np.int32, copy=False)
                    self._rg_local_indices[(sp, rg_i)] = local
                    self._rg_row_counts[(sp, rg_i)] = int(local.size)
                else:
                    self._rg_row_counts[(sp, rg_i)] = 0
            self._total_rows = int(keep_global.size)
        else:
            self._total_rows = total_rows

        self.sampler = FileLocalShuffleSampler(
            shard_rg_counts, shuffle=self.shuffle, seed=self.seed
        )

    def set_epoch(self, epoch: int) -> None:
        self._epoch_tensor[0] = int(epoch)

    def __len__(self) -> int:
        if self.world_size <= 1:
            return self._total_rows
        return self._total_rows // self.world_size

    @staticmethod
    def _yield_slab(
        slab: Dict[str, Any],
        order: Optional[np.ndarray] = None,
    ) -> Iterator[Dict[str, Any]]:
        n_rows = int(slab["n_rows"])
        indices = range(n_rows) if order is None else order.tolist()
        tensors = {k: torch.from_numpy(slab[k]) for k in _SLAB_ARRAY_KEYS}
        sids = slab["scenario_id"]
        wcs = slab["window_class"]
        for i in indices:
            yield {
                "X_hist": tensors["X_hist"][i],
                "P_0_ends": tensors["P_0_ends"][i],
                "U_fut": tensors["U_fut"][i],
                "theta": tensors["theta"][i],
                "P_ends_fut": tensors["P_ends_fut"][i],
                "mode_dP_bar": tensors["mode_dP_bar"][i],
                "mode_psi": tensors["mode_psi"][i],
                "delta_F_seg": tensors["delta_F_seg"][i],
                "m0_eos": tensors["m0_eos"][i],
                "linepack_kg": tensors["linepack_kg"][i],
                "a_tau": tensors["a_tau"][i],
                "t0_s": tensors["t0_s"][i],
                "scenario_id": sids[i],
                "window_class": wcs[i],
            }

    @staticmethod
    def _concat_slabs(slabs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(slabs) == 1:
            return slabs[0]
        merged: Dict[str, Any] = {"n_rows": sum(int(s["n_rows"]) for s in slabs)}
        for k in _SLAB_ARRAY_KEYS:
            merged[k] = np.concatenate([s[k] for s in slabs], axis=0)
        merged["scenario_id"] = [x for s in slabs for x in s["scenario_id"]]
        merged["window_class"] = [x for s in slabs for x in s["window_class"]]
        return merged

    def _compute_worker_plan(
        self,
        epoch: int,
        worker_id: int,
        num_workers: int,
    ) -> Tuple[List[Tuple[str, int]], bool, Optional[int]]:
        """Return `(worker_schedule, row_stride_for_ddp, worker_yield_cap)`."""
        full_sched = self.sampler.full_schedule(epoch=epoch)
        if self.world_size <= 1:
            sched = full_sched if num_workers <= 1 else full_sched[worker_id::num_workers]
            return sched, False, None

        # Edge case: fewer row groups than DDP ranks (e.g. tiny synthetic test shards).
        # Partition rows strided by rank across every row group and equalize total count.
        if len(full_sched) < self.world_size:
            sched = full_sched if num_workers <= 1 else full_sched[worker_id::num_workers]
            if not self.equalize_ranks:
                return sched, True, None
            # Each worker yields rows at stride world_size; cap total per rank to floor(total / W)
            worker_rows = [
                sum(
                    max(0, (self._rg_row_counts.get(item, 0) - self.rank + self.world_size - 1) // self.world_size)
                    for item in (full_sched if num_workers <= 1 else full_sched[w::num_workers])
                )
                for w in range(num_workers)
            ]
            target_rank_rows = self._total_rows // self.world_size
            rank_rows = sum(worker_rows)
            rem_excess = max(0, rank_rows - target_rank_rows)
            caps = list(worker_rows)
            for w in range(num_workers):
                cut = min(caps[w], rem_excess)
                caps[w] -= cut
                rem_excess -= cut
            return sched, True, caps[worker_id]

        rank_schedules = [full_sched[r :: self.world_size] for r in range(self.world_size)]
        my_rank_sched = rank_schedules[self.rank]
        my_worker_sched = my_rank_sched if num_workers <= 1 else my_rank_sched[worker_id::num_workers]
        if not self.equalize_ranks:
            return my_worker_sched, False, None

        rows_per_rank = [
            sum(self._rg_row_counts.get(item, 0) for item in r_sched)
            for r_sched in rank_schedules
        ]
        target_rank_rows = min(rows_per_rank)
        worker_rows = [
            sum(
                self._rg_row_counts.get(item, 0)
                for item in (my_rank_sched if num_workers <= 1 else my_rank_sched[w::num_workers])
            )
            for w in range(num_workers)
        ]
        rem_excess = max(0, sum(worker_rows) - target_rank_rows)
        caps = list(worker_rows)
        for w in range(num_workers):
            cut = min(caps[w], rem_excess)
            caps[w] -= cut
            rem_excess -= cut
        return my_worker_sched, False, caps[worker_id]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        epoch = int(self._epoch_tensor[0].item())

        schedule, row_stride_ddp, yield_cap = self._compute_worker_plan(
            epoch=epoch, worker_id=worker_id, num_workers=num_workers
        )
        if yield_cap is not None and yield_cap <= 0:
            return

        rng = np.random.default_rng(
            self.seed + 1009 * epoch + 101 * self.rank + 37 * worker_id
        )

        pf_cache: Dict[str, pq.ParquetFile] = {}
        buf_slabs: List[Dict[str, Any]] = []
        buf_rows = 0
        yielded = 0

        def _emit_capped(slab: Dict[str, Any], order: Optional[np.ndarray]) -> Iterator[Dict[str, Any]]:
            nonlocal yielded
            for item in self._yield_slab(slab, order=order):
                if yield_cap is not None and yielded >= yield_cap:
                    return
                yielded += 1
                yield item

        for sp, rg_idx in schedule:
            if yield_cap is not None and yielded >= yield_cap:
                return

            local_idx: Optional[np.ndarray] = None
            if self._rg_local_indices is not None:
                local_idx = self._rg_local_indices.get((sp, rg_idx))
                if local_idx is None or local_idx.size == 0:
                    continue

            pf = pf_cache.get(sp)
            if pf is None:
                if len(pf_cache) >= 2:
                    pf_cache.clear()
                pf = pq.ParquetFile(sp)
                pf_cache[sp] = pf

            rg_table = pf.read_row_group(
                rg_idx,
                columns=list(_SHARD_READ_COLUMNS),
                use_threads=False,
            )
            if local_idx is not None and local_idx.size < int(rg_table.num_rows):
                rg_table = rg_table.take(pa.array(local_idx, type=pa.int32()))
            if row_stride_ddp:
                stride_idx = np.arange(self.rank, int(rg_table.num_rows), self.world_size, dtype=np.int32)
                if stride_idx.size == 0:
                    del rg_table
                    continue
                rg_table = rg_table.take(pa.array(stride_idx, type=pa.int32()))

            slab = _decode_row_group_slab(rg_table, L_H=self.L_H, L_F=self.L_F)
            del rg_table

            if not self.shuffle:
                yield from _emit_capped(slab, order=None)
                continue

            buf_slabs.append(slab)
            buf_rows += int(slab["n_rows"])
            if buf_rows >= self.buffer_size:
                merged = self._concat_slabs(buf_slabs)
                buf_slabs.clear()
                buf_rows = 0
                perm = rng.permutation(int(merged["n_rows"]))
                yield from _emit_capped(merged, order=perm)
                del merged

        if buf_slabs and (yield_cap is None or yielded < yield_cap):
            merged = self._concat_slabs(buf_slabs)
            buf_slabs.clear()
            perm = rng.permutation(int(merged["n_rows"]))
            yield from _emit_capped(merged, order=perm)


# ------------------------------------------------------------------------------
# High-RAM Map-Style InMemoryTensorDataset (DistributedSampler Compatible)
# ------------------------------------------------------------------------------
_IN_MEMORY_TENSOR_CACHE: Dict[Tuple[str, ...], Dict[str, Any]] = {}


def clear_in_memory_dataset_cache() -> None:
    """Release cached in-RAM tensor stores."""
    _IN_MEMORY_TENSOR_CACHE.clear()


def _load_split_tensors_into_ram(
    shard_paths: Sequence[Union[str, Path]],
    *,
    pin_memory: bool = False,
    split_label: str = "split",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Load staged Parquet shards once into contiguous (optionally pinned) float32 CPU tensors."""
    resolved = tuple(str(Path(p).resolve()) for p in sorted(shard_paths))
    if not resolved:
        raise ValueError("InMemoryTensorDataset requires at least one shard file.")

    cached = _IN_MEMORY_TENSOR_CACHE.get(resolved)
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    total_rows = 0
    L_H = LOOKBACK_L_H
    L_F = FORECAST_L_F
    for idx, sp in enumerate(resolved):
        pf = pq.ParquetFile(sp)
        if idx == 0:
            meta = pf.schema_arrow.metadata or {}
            L_H = int(meta.get(b"sml.lookback_lh", b"13").decode("utf-8"))
            L_F = int(meta.get(b"sml.forecast_lf", b"168").decode("utf-8"))
        total_rows += int(pf.metadata.num_rows)

    tensors: Dict[str, torch.Tensor] = {
        "X_hist": torch.empty((total_rows, L_H, 6), dtype=torch.float32),
        "P_0_ends": torch.empty((total_rows, 2), dtype=torch.float32),
        "U_fut": torch.empty((total_rows, L_F, 4), dtype=torch.float32),
        "theta": torch.empty((total_rows, 3), dtype=torch.float32),
        "P_ends_fut": torch.empty((total_rows, L_F, 2), dtype=torch.float32),
        "mode_dP_bar": torch.empty((total_rows, L_F, 1), dtype=torch.float32),
        "mode_psi": torch.empty((total_rows, L_F, N_INTERIOR_MODES), dtype=torch.float32),
        "delta_F_seg": torch.empty((total_rows, L_F, N_SEGMENTS), dtype=torch.float32),
        "m0_eos": torch.empty((total_rows, 1), dtype=torch.float32),
        "linepack_kg": torch.empty((total_rows, L_F, 1), dtype=torch.float32),
        "a_tau": torch.empty((total_rows,), dtype=torch.float64),
        "t0_s": torch.empty((total_rows,), dtype=torch.int32),
    }
    scenario_ids: List[str] = []
    window_classes: List[str] = []

    offset = 0
    for sp in resolved:
        pf = pq.ParquetFile(sp)
        for rg_idx in range(int(pf.num_row_groups)):
            rg_table = pf.read_row_group(
                rg_idx,
                columns=list(_SHARD_READ_COLUMNS),
                use_threads=True,
            )
            slab = _decode_row_group_slab(rg_table, L_H=L_H, L_F=L_F)
            del rg_table
            n_r = int(slab["n_rows"])
            end = offset + n_r
            for k in _SLAB_ARRAY_KEYS:
                tensors[k][offset:end].copy_(torch.from_numpy(slab[k]))
            scenario_ids.extend(str(s) for s in slab["scenario_id"])
            window_classes.extend(str(w) for w in slab["window_class"])
            offset = end

    pinned_ok = False
    if pin_memory and torch.cuda.is_available():
        try:
            for k in _SLAB_ARRAY_KEYS:
                tensors[k] = tensors[k].pin_memory()
            pinned_ok = True
        except RuntimeError:
            pinned_ok = False

    nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
    mem_gib = float(nbytes) / (1024.0 ** 3)
    dt = max(time.perf_counter() - t0, 1e-6)
    if verbose:
        print(
            f"[RAM PRELOAD] split={split_label} | rows={total_rows:,} | "
            f"tensors={mem_gib:.2f} GiB | pinned={pinned_ok} | loaded in {dt:.2f}s"
        )

    store = {
        "tensors": tensors,
        "scenario_id": scenario_ids,
        "window_class": window_classes,
        "total_rows": total_rows,
        "L_H": L_H,
        "L_F": L_F,
        "memory_gib": mem_gib,
        "pinned": pinned_ok,
    }
    _IN_MEMORY_TENSOR_CACHE[resolved] = store
    return store


class InMemoryTensorDataset(Dataset):
    """High-RAM fast-path Dataset holding staged Parquet shards in contiguous CPU tensors.

    - Reuses cached full-split tensors across HPO trials and Stage-B without re-reading disk.
    - Supports deterministic class-stratified `subset_fraction` via zero-copy index views.
    - Implements `__getitems__` so PyTorch DataLoader (and DistributedSampler) slices full
      mini-batches in one C++ operation.
    """

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        *,
        subset_fraction: float = 1.0,
        seed: int = 20261205,
        epoch: int = 0,
        pin_memory: bool = False,
        split_label: str = "split",
        verbose: bool = True,
    ) -> None:
        super().__init__()
        self.shard_paths: List[str] = [str(Path(p)) for p in sorted(shard_paths)]
        self.subset_fraction = float(subset_fraction)
        self.seed = int(seed)
        self.epoch = int(epoch)

        store = _load_split_tensors_into_ram(
            self.shard_paths,
            pin_memory=bool(pin_memory),
            split_label=split_label,
            verbose=verbose,
        )
        self.tensors: Dict[str, torch.Tensor] = store["tensors"]
        self.scenario_id: List[str] = store["scenario_id"]
        self.window_class: List[str] = store["window_class"]
        self.L_H: int = int(store["L_H"])
        self.L_F: int = int(store["L_F"])
        self.memory_gib: float = float(store["memory_gib"])
        self.pinned: bool = bool(store["pinned"])
        self._full_rows: int = int(store["total_rows"])

        active_np = select_stratified_subset_indices(
            self.window_class,
            self.subset_fraction,
            seed=self.seed,
        )
        self.active_indices: np.ndarray = active_np
        self._active_idx_t: torch.Tensor = torch.from_numpy(active_np.astype(np.int64, copy=False))
        self._is_full: bool = int(active_np.size) == self._full_rows

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self.active_indices.size)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        phys_i = int(idx) if self._is_full else int(self.active_indices[int(idx)])
        out: Dict[str, Any] = {k: self.tensors[k][phys_i] for k in _SLAB_ARRAY_KEYS}
        out["scenario_id"] = self.scenario_id[phys_i]
        out["window_class"] = self.window_class[phys_i]
        return out

    def get_batch(self, indices: Sequence[int]) -> Dict[str, Any]:
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        phys_t = idx_t if self._is_full else self._active_idx_t.index_select(0, idx_t)
        phys_list = phys_t.tolist()
        out: Dict[str, Any] = {
            k: self.tensors[k].index_select(0, phys_t) for k in _SLAB_ARRAY_KEYS
        }
        out["scenario_id"] = [self.scenario_id[i] for i in phys_list]
        out["window_class"] = [self.window_class[i] for i in phys_list]
        return out

    def __getitems__(self, indices: Sequence[int]) -> Dict[str, Any]:
        return self.get_batch(indices)


class _EpochSeededSampler(Sampler[int]):
    """Deterministic per-epoch sampler honoring `dataset.set_epoch(epoch)`."""

    def __init__(self, dataset: Any, *, shuffle: bool = True, seed: int = 20261205) -> None:
        self.dataset = dataset
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = int(getattr(dataset, "epoch", 0))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(int(epoch))

    def __iter__(self) -> Iterator[int]:
        n = len(self.dataset)
        if not self.shuffle:
            return iter(range(n))
        epoch = int(getattr(self.dataset, "epoch", self.epoch))
        rng = np.random.default_rng(self.seed + 1009 * epoch)
        return iter(rng.permutation(n).tolist())

    def __len__(self) -> int:
        return len(self.dataset)


def _identity_collate(batch: Dict[str, Any]) -> Dict[str, Any]:
    return batch


def _dataloader_worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def set_dataloader_epoch(loader: DataLoader, epoch: int) -> None:
    """Propagate epoch index to both `loader.sampler` (e.g. DistributedSampler) and `loader.dataset`."""
    ep = int(epoch)
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(ep)
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and hasattr(dataset, "set_epoch"):
        dataset.set_epoch(ep)


def make_dataloader(
    projection_dir: Union[str, Path],
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    buffer_size: int = 4096,
    seed: int = 20261205,
    epoch: int = 0,
    pin_memory: bool = False,
    preload_ram: bool = False,
    subset_fraction: float = 1.0,
    prefetch_factor: int = 4,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    drop_last: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader over `<projection_dir>/shards/<split>/shard_*.parquet`.

    Supports both single-GPU/CPU execution and 2x T4 `DistributedDataParallel` (DDP):
    - When `preload_ram=True`: uses `InMemoryTensorDataset` (`num_workers=0`, vectorized
      `__getitems__` batch slicing) paired with PyTorch `DistributedSampler` when
      `distributed=True` or `world_size > 1`, or `_EpochSeededSampler` otherwise.
    - When `preload_ram=False`: uses streaming `ParquetShardDataset` with rank-partitioned
      deadlock-free row-group equalization when `distributed=True` or `world_size > 1`.
    """
    split_dir = Path(projection_dir) / "shards" / str(split)
    shard_paths = sorted(split_dir.glob("shard_*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No Parquet shards found under {split_dir}")

    eff_world = max(1, int(world_size))
    eff_rank = int(rank)
    use_ddp = bool(distributed) or eff_world > 1
    if use_ddp and eff_world == 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        eff_world = int(torch.distributed.get_world_size())
        eff_rank = int(torch.distributed.get_rank())
    if not (0 <= eff_rank < eff_world):
        raise ValueError(f"rank={eff_rank} must satisfy 0 <= rank < world_size={eff_world}")

    eff_pin = bool(pin_memory and torch.cuda.is_available())

    if bool(preload_ram):
        ds_mem = InMemoryTensorDataset(
            shard_paths,
            subset_fraction=float(subset_fraction),
            seed=int(seed),
            epoch=int(epoch),
            pin_memory=eff_pin,
            split_label=str(split),
        )
        if use_ddp and eff_world > 1:
            sampler: Sampler[int] = DistributedSampler(
                ds_mem,
                num_replicas=eff_world,
                rank=eff_rank,
                shuffle=bool(shuffle),
                seed=int(seed),
                drop_last=bool(drop_last),
            )
            sampler.set_epoch(int(epoch))
        else:
            sampler = _EpochSeededSampler(ds_mem, shuffle=bool(shuffle), seed=int(seed))
        return DataLoader(
            ds_mem,
            batch_size=int(batch_size),
            sampler=sampler,
            num_workers=0,
            pin_memory=eff_pin,
            drop_last=bool(drop_last),
            collate_fn=_identity_collate,
        )

    ds = ParquetShardDataset(
        shard_paths,
        shuffle=bool(shuffle),
        buffer_size=int(buffer_size),
        seed=int(seed),
        epoch=int(epoch),
        subset_fraction=float(subset_fraction),
        rank=eff_rank if use_ddp else 0,
        world_size=eff_world if use_ddp else 1,
        equalize_ranks=use_ddp and eff_world > 1,
    )
    eff_workers = max(0, int(num_workers))
    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "num_workers": eff_workers,
        "pin_memory": eff_pin,
        "drop_last": bool(drop_last),
    }
    if eff_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["worker_init_fn"] = _dataloader_worker_init
        kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(ds, **kwargs)


__all__ = [
    "ALL_EVAL_SPLITS",
    "EXPECTED_ALL_SPLITS",
    "WINDOW_CLASSES",
    "N_NODES",
    "N_INTERIOR_MODES",
    "N_SEGMENTS",
    "LOOKBACK_L_H",
    "FORECAST_L_F",
    "MODE_PSI_COLUMNS",
    "DELTA_F_SEG_COLUMNS",
    "EXPECTED_NORM_KEYS",
    "THETA_PRIOR_MEAN",
    "THETA_PRIOR_STD",
    "THETA_BOUNDS",
    "PIPELINE_LENGTH_M",
    "PIPELINE_DIAMETER_M",
    "PIPELINE_ROUGHNESS_M",
    "PIPELINE_GRAVITY_M_S2",
    "PCHIP_F_SHAPE_40",
    "fsl_float32_zerocopy",
    "_fsl_float32_zerocopy",
    "sha256_file",
    "assert_projection_tree_ready",
    "discover_projection_assets",
    "PipelineNormalizer",
    "select_stratified_subset_indices",
    "StratifiedSubsetSampler",
    "FileLocalShuffleSampler",
    "ParquetShardDataset",
    "InMemoryTensorDataset",
    "clear_in_memory_dataset_cache",
    "set_dataloader_epoch",
    "make_dataloader",
]

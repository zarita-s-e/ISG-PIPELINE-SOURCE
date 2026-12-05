"""Phase-2 Projection Compiler, Virtual SCADA Slicer, Welford Stats & Fast PyTorch Loader (SPEC-DG-V4.1 §7).

Compiles a pinned Phase-1 Physics Pool view into disposable float32 Zstd PyArrow
shards with ZERO PDE re-runs:
1. Exact 900s -> 3600s telescoping coarsener (§3.1.3).
2. Trajectory-first Virtual SCADA operator H(x) over 0..240h + clean exogenous U_fut (§7.1).
3. Full-rank 38-mode interior spatial modal projection (DST-I default or train-POD override) (§7.2).
4. Contiguous Zstd PyArrow shards (target 64-128 MB, row_group_size=512) under
   `<projections_dir>/<view_id>__<projection_tag>/shards/{train,val,test,ood_*}/shard_XXXX.parquet`.
5. Online Welford statistics + quantiles strictly over `shards/train/*.parquet` -> `normalization.json` (§7.3).
6. High-throughput PyTorch `ShardDataset` + `FileLocalShuffleSampler` for Gate D (>= 3,000 windows/s).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd  # noqa: F401  # avoid lazy 1.4s import inside pq.write_table
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
import yaml

from .modal import (
    N_INTERIOR_MODES,
    N_NODES,
    N_SEGMENTS,
    VALID_MODAL_BASES,
    build_dst1_interior_basis,
    compute_chord_residual,
    delta_flow_column_names,
    fit_train_pod_svd_basis,
    mode_column_names,
    project_pressure_profile,
    save_modal_basis,
)
from .observation import (
    ALLOWED_P_0_ENDS_CHANNELS,
    ALLOWED_U_FUT_CHANNELS,
    ALLOWED_X_HIST_CHANNELS,
    VirtualSCADAConfig,
    apply_virtual_scada,
    derive_rng_obs,
    validate_model_input_keys,
    validate_x_hist_channels,
)


MODE_PSI_COLUMNS: Tuple[str, ...] = tuple(mode_column_names(N_INTERIOR_MODES))
DELTA_F_SEG_COLUMNS: Tuple[str, ...] = tuple(delta_flow_column_names(N_SEGMENTS))

EXPECTED_TENSOR_KEYS: FrozenSet[str] = frozenset(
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

SHARD_METADATA_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "seed_hex",
    "t0_s",
    "a_tau",
    "window_class",
    "alpha_eps",
    "k_c",
    "eps_drift_kg_s",
)

WINDOW_CLASSES: Tuple[str, ...] = ("steady_state", "mild_transient", "heavy_transient")

INSTANTANEOUS_TRAJ_KEYS: Tuple[str, ...] = (
    "step_idx",
    "t_s",
    "is_steady_prefix",
    "P_in_bar",
    "P_out_bar",
    "m_in_inst_kg_s",
    "m_out_inst_kg_s",
    "T_in_inst_K",
    "T_out_inst_K",
    "P_node_bar",
    "F_seg_kg_s",
    "T_node_K",
    "linepack_eos_kg",
    "linepack_baro_kg",
    "linepack_flow_kg",
    "m_steady_ref_kg",
    "recovery_95_flag",
)

QUADRATURE_TRAJ_KEYS: Tuple[str, ...] = (
    "m_in_quad_kg_s",
    "m_out_quad_kg_s",
    "T_in_quad_K",
    "T_out_quad_K",
    "P_in_quad_bar",
    "P_out_quad_bar",
)

PHASE2_REQUIRED_POOL_COLUMNS: Tuple[str, ...] = (
    "t_s",
    "is_steady_prefix",
    "P_in_bar",
    "P_out_bar",
    "m_in_inst_kg_s",
    "m_out_inst_kg_s",
    "m_in_quad_kg_s",
    "m_out_quad_kg_s",
    "T_in_quad_K",
    "T_out_quad_K",
    "P_node_bar",
    "F_seg_kg_s",
    "linepack_eos_kg",
)


@dataclass(frozen=True)
class Phase2ProjectionConfig:
    """Typed Phase-2 projection compiler configuration matching SPEC-DG-V4.1 §10.1."""

    physics_pool_dir: str = "data/physics_pool"
    projections_dir: str = "data/projections"
    cadence_s: int = 3600
    base_cadence_s: int = 900
    lookback_knots_lh: int = 13
    forecast_knots_lf: int = 168
    stride_train_h: float = 6.0
    stride_eval_h: float = 12.0
    modal_basis: str = "dst_i_orthonormal"
    n_interior_modes: int = N_INTERIOR_MODES
    n_nodes: int = N_NODES
    n_segments: int = N_SEGMENTS
    shard_target_mb: int = 96
    row_group_size: int = 512
    zstd_compression_level: int = 1
    steady_state_a_tau_threshold: float = 1.0e-12
    heavy_transient_a_tau_threshold: float = 5.0e-9
    min_normalized_feature_std: float = 1.0e-6
    virtual_scada: VirtualSCADAConfig = field(default_factory=VirtualSCADAConfig)

    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "Phase2ProjectionConfig":
        with open(Path(config_path), "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Phase2ProjectionConfig":
        pool_cfg = raw.get("pool", {}) or {}
        proj_cfg = raw.get("phase2_projection", raw) or {}
        qa_cfg = raw.get("qa_gates", {}) or {}
        vscada_cfg = proj_cfg.get("virtual_scada", {}) or {}
        modal_basis = str(proj_cfg.get("modal_basis", "dst_i_orthonormal"))
        if modal_basis not in VALID_MODAL_BASES:
            raise ValueError(
                f"Unsupported modal_basis {modal_basis!r}. Expected one of {VALID_MODAL_BASES}."
            )
        cadence_s = int(proj_cfg.get("cadence_s", 3600))
        base_cadence_s = int(proj_cfg.get("base_cadence_s", 900))
        if cadence_s <= 0 or base_cadence_s <= 0 or (cadence_s % base_cadence_s != 0):
            raise ValueError(
                f"cadence_s ({cadence_s}) must be a positive integer multiple of base_cadence_s ({base_cadence_s})."
            )
        n_nodes = int(proj_cfg.get("n_nodes", N_NODES))
        n_interior_modes = int(proj_cfg.get("n_interior_modes", n_nodes - 2))
        if n_interior_modes != n_nodes - 2:
            raise ValueError(
                f"n_interior_modes ({n_interior_modes}) must equal n_nodes - 2 ({n_nodes - 2})."
            )
        return cls(
            physics_pool_dir=str(pool_cfg.get("physics_pool_dir", raw.get("physics_pool_dir", "data/physics_pool"))),
            projections_dir=str(pool_cfg.get("projections_dir", raw.get("projections_dir", "data/projections"))),
            cadence_s=cadence_s,
            base_cadence_s=base_cadence_s,
            lookback_knots_lh=int(proj_cfg.get("lookback_knots_lh", 13)),
            forecast_knots_lf=int(proj_cfg.get("forecast_knots_lf", 168)),
            stride_train_h=float(proj_cfg.get("stride_train_h", 6.0)),
            stride_eval_h=float(proj_cfg.get("stride_eval_h", 12.0)),
            modal_basis=modal_basis,
            n_interior_modes=n_interior_modes,
            n_nodes=n_nodes,
            n_segments=int(proj_cfg.get("n_segments", n_nodes - 1)),
            shard_target_mb=int(proj_cfg.get("shard_target_mb", 96)),
            row_group_size=int(proj_cfg.get("row_group_size", 512)),
            zstd_compression_level=int(proj_cfg.get("zstd_compression_level", 1)),
            steady_state_a_tau_threshold=float(proj_cfg.get("steady_state_a_tau_threshold", 1.0e-12)),
            heavy_transient_a_tau_threshold=float(proj_cfg.get("heavy_transient_a_tau_threshold", 5.0e-9)),
            min_normalized_feature_std=float(
                qa_cfg.get(
                    "min_normalized_feature_std",
                    proj_cfg.get("min_normalized_feature_std", 1.0e-6),
                )
            ),
            virtual_scada=VirtualSCADAConfig.from_dict(vscada_cfg),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["virtual_scada"] = self.virtual_scada.to_dict()
        return d


def coarsen_trajectory_telescoping(
    traj_base: Mapping[str, np.ndarray],
    cadence_s: int = 3600,
    base_cadence_s: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Exact telescoping coarsener from dt_base (900s) to target cadence dt (3600s) (§3.1.3).

    - Instantaneous states at knot m are sampled directly at k = R * m (zero interpolation).
    - Backward interval quadratures at m >= 1 are exact unweighted means of R consecutive
      base intervals: (1/R) * sum_{r=0}^{R-1} u_bar_{R*m - r}, with m=0 kept as u_bar_0.
    """
    t_s = np.asarray(traj_base["t_s"])
    if t_s.ndim != 1 or t_s.shape[0] < 2:
        raise ValueError(f"Trajectory t_s must be 1-D with length >= 2, got shape {t_s.shape}")

    inferred_base_dt = int(round(float(t_s[1] - t_s[0])))
    dt_base = int(base_cadence_s) if base_cadence_s is not None else inferred_base_dt
    dt_target = int(cadence_s)
    if dt_target == inferred_base_dt:
        return {k: np.asarray(v) for k, v in traj_base.items()}
    if dt_target % dt_base != 0 or dt_target < dt_base:
        raise ValueError(
            f"Target cadence_s={dt_target} must be a positive multiple of base_cadence_s={dt_base}."
        )
    if inferred_base_dt != dt_base:
        raise ValueError(
            f"Trajectory spacing {inferred_base_dt}s does not match base_cadence_s={dt_base}s."
        )

    factor = dt_target // dt_base
    n_base = t_s.shape[0]
    if (n_base - 1) % factor != 0:
        raise ValueError(
            f"Base trajectory length {n_base} (intervals={n_base - 1}) is not divisible by coarsening factor {factor}."
        )
    n_coarse = (n_base - 1) // factor + 1

    out: Dict[str, np.ndarray] = {}
    for key, val in traj_base.items():
        arr = np.asarray(val)
        if arr.ndim == 0:
            out[key] = arr
            continue
        if key in QUADRATURE_TRAJ_KEYS:
            arr_f64 = np.asarray(arr, dtype=np.float64)
            coarse = np.empty((n_coarse,) + arr_f64.shape[1:], dtype=np.float64)
            coarse[0] = arr_f64[0]
            tail = arr_f64[1:].reshape((n_coarse - 1, factor) + arr_f64.shape[1:])
            coarse[1:] = tail.mean(axis=1)
            out[key] = coarse
        elif key in INSTANTANEOUS_TRAJ_KEYS or arr.shape[0] == n_base:
            out[key] = arr[::factor]
        else:
            out[key] = arr

    return out


def classify_window_excitation(
    a_tau: float,
    *,
    steady_threshold: float = 1.0e-12,
    heavy_threshold: float = 5.0e-9,
) -> str:
    """Classify a window by lookback excitation energy a(tau) [bar^2/s^2]."""
    val = float(a_tau)
    if val <= steady_threshold:
        return "steady_state"
    if val >= heavy_threshold:
        return "heavy_transient"
    return "mild_transient"


def compute_window_excitation_energy(
    P_in_hist_clean: np.ndarray,
    P_out_hist_clean: np.ndarray,
    cadence_s: float,
) -> float:
    """Compute lookback excitation energy a(tau) = mean((dP_in/dt)^2 + (dP_out/dt)^2) [bar^2/s^2]."""
    p_in = np.asarray(P_in_hist_clean, dtype=np.float64)
    p_out = np.asarray(P_out_hist_clean, dtype=np.float64)
    if p_in.shape[0] < 2:
        return 0.0
    dt = float(cadence_s)
    dp_in = np.diff(p_in) / dt
    dp_out = np.diff(p_out) / dt
    return float(np.mean(dp_in * dp_in + dp_out * dp_out))


def extract_windows_from_trajectory(
    traj_900s: Mapping[str, np.ndarray],
    scenario_meta: Mapping[str, Any],
    psi_basis: np.ndarray,
    cfg: Optional[Phase2ProjectionConfig] = None,
    *,
    rng_obs: Optional[np.random.Generator] = None,
    stride_h: Optional[float] = None,
    split: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile sliding windows from a single Phase-1 trajectory (supports Gate C.1/T-11).

    Applies exact telescoping coarsening, trajectory-first Virtual SCADA H(x) continuously
    from t=0..240h, clean U_fut construction, 38-mode interior projection, and strict
    causal slicing (`max(t_hist) == t0 < min(t_fut) == t0 + dt`).
    """
    config = cfg if cfg is not None else Phase2ProjectionConfig()
    traj_coarse = coarsen_trajectory_telescoping(
        traj_900s,
        cadence_s=config.cadence_s,
        base_cadence_s=config.base_cadence_s,
    )

    t_s = np.asarray(traj_coarse["t_s"], dtype=np.int32)
    n_steps = int(t_s.shape[0])
    L_H = config.lookback_knots_lh
    L_F = config.forecast_knots_lf

    if n_steps < L_H + L_F:
        raise ValueError(
            f"Coarsened trajectory length {n_steps} is shorter than L_H + L_F = {L_H + L_F}."
        )

    eff_split = str(split if split is not None else scenario_meta.get("split", "train"))
    if stride_h is None:
        eff_stride_h = config.stride_train_h if eff_split == "train" else config.stride_eval_h
    else:
        eff_stride_h = float(stride_h)
    stride_steps = max(1, int(round(eff_stride_h * 3600.0 / float(config.cadence_s))))

    eps_drift = float(
        scenario_meta.get(
            "lhs_eps_drift_prior_kg_s",
            scenario_meta.get("eps_drift_kg_s", 0.0),
        )
    )
    alpha_eps = float(scenario_meta.get("alpha_eps", 1.0))
    k_c = float(scenario_meta.get("k_c", 1.0))
    scenario_id = str(scenario_meta.get("scenario_id", "unknown"))
    seed_hex = str(scenario_meta.get("seed_hex", ""))

    obs_rng = (
        rng_obs
        if rng_obs is not None
        else derive_rng_obs(
            seed_hex=seed_hex or None,
            campaign_id=str(scenario_meta.get("campaign_id", "default")),
            sobol_idx=(
                int(scenario_meta["sobol_idx"])
                if scenario_meta.get("sobol_idx") is not None
                else None
            ),
            scenario_id=scenario_id,
        )
    )

    # 1. Trajectory-first Virtual SCADA H(x) over the full continuous trajectory [0, 240h].
    obs = apply_virtual_scada(
        traj_coarse,
        eps_drift_kg_s=eps_drift,
        rng_obs=obs_rng,
        config=config.virtual_scada,
    )
    X_obs_f32 = obs["X_obs_full"].astype(np.float32)  # (M, 6)
    U_sched_f32 = obs["U_sched_full"].astype(np.float32)  # (M, 4)

    # 2. Clean physical targets projected ONCE across the coarsened trajectory in float64,
    #    then cast to contiguous float32 BEFORE window fancy-indexing for 5x lower bandwidth.
    P_node_bar = np.asarray(traj_coarse["P_node_bar"], dtype=np.float64)  # (M, 40)
    F_seg_kg_s = np.asarray(traj_coarse["F_seg_kg_s"], dtype=np.float64)  # (M, 39)
    P_in_clean = np.asarray(traj_coarse["P_in_bar"], dtype=np.float64)  # (M,)
    P_out_clean = np.asarray(traj_coarse["P_out_bar"], dtype=np.float64)  # (M,)
    m_in_inst = np.asarray(traj_coarse["m_in_inst_kg_s"], dtype=np.float64)  # (M,)
    m_out_inst = np.asarray(traj_coarse["m_out_inst_kg_s"], dtype=np.float64)  # (M,)
    linepack_eos_f32 = np.asarray(traj_coarse["linepack_eos_kg"], dtype=np.float32)  # (M,)

    mode_coeffs_cm = np.ascontiguousarray(
        psi_basis @ compute_chord_residual(P_node_bar)[:, 1:-1].T, dtype=np.float32
    )  # (38, M)
    P_ends_f32 = np.column_stack((P_node_bar[:, 0], P_node_bar[:, -1])).astype(np.float32)  # (M, 2)
    mode_dP_f32 = (P_node_bar[:, 0] - P_node_bar[:, -1]).astype(np.float32)  # (M,)
    m_mean_inst = 0.5 * (m_in_inst + m_out_inst)  # (M,)
    delta_F_cm = np.ascontiguousarray((F_seg_kg_s - m_mean_inst[:, None]).T, dtype=np.float32)  # (39, M)

    # 3. Vectorized causal window slicing: hist = [idx0-(L_H-1)..idx0], fut = [idx0+1..idx0+L_F].
    idx0_min = L_H - 1
    idx0_max = (n_steps - 1) - L_F
    origins = np.arange(idx0_min, idx0_max + 1, stride_steps, dtype=np.int64)
    n_win = int(origins.shape[0])

    hist_idx = origins[:, None] - (L_H - 1) + np.arange(L_H, dtype=np.int64)[None, :]
    fut_idx = origins[:, None] + 1 + np.arange(L_F, dtype=np.int64)[None, :]

    t_hist_s = t_s[hist_idx]  # (W, L_H)
    t_fut_s = t_s[fut_idx]  # (W, L_F)
    t0_s = t_s[origins]  # (W,)

    # Strict causal boundary assertion: max(t_hist) == t0 < min(t_fut) == t0 + dt.
    if n_win > 0:
        if not np.all(t_hist_s[:, -1] == t0_s):
            raise AssertionError("Causal violation: max(t_hist) != t0.")
        if not np.all(t_fut_s[:, 0] == t0_s + config.cadence_s):
            raise AssertionError("Causal violation: min(t_fut) != t0 + dt.")

    X_hist = X_obs_f32[hist_idx]  # (W, L_H, 6)
    P_0_ends = np.ascontiguousarray(X_hist[:, -1, [0, 3]], dtype=np.float32)  # (W, 2)
    U_fut = U_sched_f32[fut_idx]  # (W, L_F, 4)
    P_ends_fut = P_ends_f32[fut_idx]  # (W, L_F, 2)
    mode_dP_bar = mode_dP_f32[fut_idx]  # (W, L_F)
    mode_psi_mwt = mode_coeffs_cm[:, fut_idx]  # (38, W, L_F) contiguous per mode
    delta_F_jwt = delta_F_cm[:, fut_idx]  # (39, W, L_F) contiguous per segment
    m0_eos = linepack_eos_f32[origins]  # (W,)
    linepack_kg = linepack_eos_f32[fut_idx]  # (W, L_F)

    # Gate C.2 allowlist verification on model input contract.
    validate_model_input_keys({"X_hist": X_hist, "P_0_ends": P_0_ends, "U_fut": U_fut})
    validate_x_hist_channels(ALLOWED_X_HIST_CHANNELS)

    # Lookback excitation energy a_tau over clean boundary pressures [bar^2/s^2].
    dt_f = float(config.cadence_s)
    p_in_h = P_in_clean[hist_idx]  # (W, L_H)
    p_out_h = P_out_clean[hist_idx]  # (W, L_H)
    dp_in_dt = np.diff(p_in_h, axis=1) / dt_f
    dp_out_dt = np.diff(p_out_h, axis=1) / dt_f
    a_tau = np.mean(dp_in_dt * dp_in_dt + dp_out_dt * dp_out_dt, axis=1).astype(np.float64)

    window_class = np.where(
        a_tau <= config.steady_state_a_tau_threshold,
        "steady_state",
        np.where(
            a_tau >= config.heavy_transient_a_tau_threshold,
            "heavy_transient",
            "mild_transient",
        ),
    ).astype(object)

    return {
        "X_hist": X_hist,
        "P_0_ends": P_0_ends,
        "U_fut": U_fut,
        "P_ends_fut": P_ends_fut,
        "mode_dP_bar": mode_dP_bar,
        # Zero-copy (W, L_F, C) public views backed by contiguous (C, W, L_F) buffers
        "mode_psi": mode_psi_mwt.transpose(1, 2, 0),
        "delta_F_seg": delta_F_jwt.transpose(1, 2, 0),
        "_mode_psi_mwt": mode_psi_mwt,
        "_delta_F_jwt": delta_F_jwt,
        "m0_eos": m0_eos,
        "linepack_kg": linepack_kg,
        "scenario_id": np.full(n_win, scenario_id, dtype=object),
        "seed_hex": np.full(n_win, seed_hex, dtype=object),
        "t0_s": t0_s.astype(np.int32),
        "t_hist_s": t_hist_s.astype(np.int32),
        "t_fut_s": t_fut_s.astype(np.int32),
        "a_tau": a_tau,
        "window_class": window_class,
        "alpha_eps": np.full(n_win, alpha_eps, dtype=np.float32),
        "k_c": np.full(n_win, k_c, dtype=np.float32),
        "eps_drift_kg_s": np.full(n_win, eps_drift, dtype=np.float32),
    }


def build_phase2_shard_schema(
    L_H: int = 13,
    L_F: int = 168,
    n_modes: int = N_INTERIOR_MODES,
    n_segments: int = N_SEGMENTS,
    metadata: Optional[Mapping[str, str]] = None,
) -> pa.Schema:
    """Construct the strict float32 allowlisted PyArrow schema for Phase-2 shards (§7.2)."""
    fields: List[pa.Field] = [
        pa.field("X_hist", pa.list_(pa.float32(), int(L_H) * 6), nullable=False),
        pa.field("P_0_ends", pa.list_(pa.float32(), 2), nullable=False),
        pa.field("U_fut", pa.list_(pa.float32(), int(L_F) * 4), nullable=False),
        pa.field("P_ends_fut", pa.list_(pa.float32(), int(L_F) * 2), nullable=False),
        pa.field("mode_dP_bar", pa.list_(pa.float32(), int(L_F)), nullable=False),
    ]
    for col in mode_column_names(n_modes):
        fields.append(pa.field(col, pa.list_(pa.float32(), int(L_F)), nullable=False))
    for col in delta_flow_column_names(n_segments):
        fields.append(pa.field(col, pa.list_(pa.float32(), int(L_F)), nullable=False))
    fields.extend(
        [
            pa.field("m0_eos", pa.float32(), nullable=False),
            pa.field("linepack_kg", pa.list_(pa.float32(), int(L_F)), nullable=False),
            # Metadata (never fed to forward network)
            pa.field("scenario_id", pa.string(), nullable=False),
            pa.field("seed_hex", pa.string(), nullable=False),
            pa.field("t0_s", pa.int32(), nullable=False),
            pa.field("a_tau", pa.float64(), nullable=False),
            pa.field("window_class", pa.string(), nullable=False),
            pa.field("alpha_eps", pa.float32(), nullable=False),
            pa.field("k_c", pa.float32(), nullable=False),
            pa.field("eps_drift_kg_s", pa.float32(), nullable=False),
        ]
    )
    meta_bytes = {
        b"sml.schema_id": b"sml-proj-shard-v4.1",
        b"sml.lookback_lh": str(int(L_H)).encode("utf-8"),
        b"sml.forecast_lf": str(int(L_F)).encode("utf-8"),
        b"sml.n_modes": str(int(n_modes)).encode("utf-8"),
        b"sml.n_segments": str(int(n_segments)).encode("utf-8"),
    }
    if metadata:
        for k, v in metadata.items():
            meta_bytes[str(k).encode("utf-8")] = str(v).encode("utf-8")
    return pa.schema(fields, metadata=meta_bytes)


def _fsl_float32_zerocopy(arr: np.ndarray, width: int) -> pa.FixedSizeListArray:
    """Wrap a contiguous float32 array in FixedSizeListArray with zero null-scan copy."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    child = pa.Array.from_buffers(pa.float32(), flat.size, [None, pa.py_buffer(flat)])
    return pa.FixedSizeListArray.from_arrays(child, int(width))


def _window_chunks_to_arrays_and_table(
    chunks: Sequence[Mapping[str, np.ndarray]],
    schema: pa.Schema,
    L_H: int,
    L_F: int,
    n_modes: int,
    n_segments: int,
) -> Tuple[pa.Table, Dict[str, np.ndarray]]:
    """Convert accumulated per-scenario window dicts into a contiguous PyArrow table + raw float32 slabs."""
    if not chunks:
        return schema.empty_table(), {}

    X_hist = np.concatenate([c["X_hist"] for c in chunks], axis=0)
    P_0_ends = np.concatenate([c["P_0_ends"] for c in chunks], axis=0)
    U_fut = np.concatenate([c["U_fut"] for c in chunks], axis=0)
    P_ends_fut = np.concatenate([c["P_ends_fut"] for c in chunks], axis=0)
    mode_dP_bar = np.concatenate([c["mode_dP_bar"] for c in chunks], axis=0)
    m0_eos = np.ascontiguousarray(np.concatenate([c["m0_eos"] for c in chunks], axis=0), dtype=np.float32)
    linepack_kg = np.concatenate([c["linepack_kg"] for c in chunks], axis=0)

    if "_mode_psi_mwt" in chunks[0]:
        mode_mwt = np.concatenate([c["_mode_psi_mwt"] for c in chunks], axis=1)  # (38, W, L_F)
    else:
        mode_mwt = np.ascontiguousarray(
            np.concatenate([c["mode_psi"] for c in chunks], axis=0).transpose(2, 0, 1),
            dtype=np.float32,
        )

    if "_delta_F_jwt" in chunks[0]:
        df_jwt = np.concatenate([c["_delta_F_jwt"] for c in chunks], axis=1)  # (39, W, L_F)
    else:
        df_jwt = np.ascontiguousarray(
            np.concatenate([c["delta_F_seg"] for c in chunks], axis=0).transpose(2, 0, 1),
            dtype=np.float32,
        )

    scenario_id = np.concatenate([c["scenario_id"] for c in chunks], axis=0)
    seed_hex = np.concatenate([c["seed_hex"] for c in chunks], axis=0)
    t0_s = np.ascontiguousarray(np.concatenate([c["t0_s"] for c in chunks], axis=0), dtype=np.int32)
    a_tau = np.ascontiguousarray(np.concatenate([c["a_tau"] for c in chunks], axis=0), dtype=np.float64)
    window_class = np.concatenate([c["window_class"] for c in chunks], axis=0)
    alpha_eps = np.ascontiguousarray(np.concatenate([c["alpha_eps"] for c in chunks], axis=0), dtype=np.float32)
    k_c = np.ascontiguousarray(np.concatenate([c["k_c"] for c in chunks], axis=0), dtype=np.float32)
    eps_drift = np.ascontiguousarray(np.concatenate([c["eps_drift_kg_s"] for c in chunks], axis=0), dtype=np.float32)

    arrays: List[pa.Array] = [
        _fsl_float32_zerocopy(X_hist, L_H * 6),
        _fsl_float32_zerocopy(P_0_ends, 2),
        _fsl_float32_zerocopy(U_fut, L_F * 4),
        _fsl_float32_zerocopy(P_ends_fut, L_F * 2),
        _fsl_float32_zerocopy(mode_dP_bar, L_F),
    ]
    for m in range(n_modes):
        arrays.append(_fsl_float32_zerocopy(mode_mwt[m], L_F))
    for j in range(n_segments):
        arrays.append(_fsl_float32_zerocopy(df_jwt[j], L_F))
    arrays.extend(
        [
            pa.Array.from_buffers(pa.float32(), m0_eos.size, [None, pa.py_buffer(m0_eos)]),
            _fsl_float32_zerocopy(linepack_kg, L_F),
            pa.array(scenario_id.tolist(), type=pa.string()),
            pa.array(seed_hex.tolist(), type=pa.string()),
            pa.Array.from_buffers(pa.int32(), t0_s.size, [None, pa.py_buffer(t0_s)]),
            pa.Array.from_buffers(pa.float64(), a_tau.size, [None, pa.py_buffer(a_tau)]),
            pa.array(window_class.tolist(), type=pa.string()),
            pa.Array.from_buffers(pa.float32(), alpha_eps.size, [None, pa.py_buffer(alpha_eps)]),
            pa.Array.from_buffers(pa.float32(), k_c.size, [None, pa.py_buffer(k_c)]),
            pa.Array.from_buffers(pa.float32(), eps_drift.size, [None, pa.py_buffer(eps_drift)]),
        ]
    )
    slabs = {
        "X_hist": X_hist,
        "P_0_ends": P_0_ends,
        "U_fut": U_fut,
        "P_ends_fut": P_ends_fut,
        "mode_dP_bar": mode_dP_bar,
        "mode_mwt": mode_mwt,
        "df_jwt": df_jwt,
        "m0_eos": m0_eos,
        "linepack_kg": linepack_kg,
    }
    return pa.Table.from_arrays(arrays, schema=schema), slabs


def _window_chunks_to_arrow_table(
    chunks: Sequence[Mapping[str, np.ndarray]],
    schema: pa.Schema,
    L_H: int,
    L_F: int,
    n_modes: int,
    n_segments: int,
) -> pa.Table:
    """Convert accumulated per-scenario window dicts into a contiguous PyArrow table (zero-copy buffers)."""
    table, _ = _window_chunks_to_arrays_and_table(chunks, schema, L_H, L_F, n_modes, n_segments)
    return table


def _write_shard_parquet(
    table: pa.Table,
    out_path: Path,
    *,
    row_group_size: int,
    compression_level: int,
) -> Path:
    """Write a Zstd PyArrow shard avoiding expensive dictionary hashing on float32 list arrays."""
    pq.write_table(
        table,
        out_path,
        compression="zstd",
        compression_level=int(compression_level),
        row_group_size=int(row_group_size),
        use_dictionary=["scenario_id", "seed_hex", "window_class"],
        write_statistics=["scenario_id", "t0_s", "a_tau", "window_class", "m0_eos"],
        use_byte_stream_split=["m0_eos", "a_tau", "alpha_eps", "k_c", "eps_drift_kg_s"],
    )
    return out_path


class _TrainNormTracker:
    """Thread-safe online Welford tracker updated exclusively from flushed train shard slabs."""

    def __init__(self, n_modes: int = N_INTERIOR_MODES, n_segments: int = N_SEGMENTS) -> None:
        import threading

        self._lock = threading.Lock()
        self.n_modes = int(n_modes)
        self.n_segments = int(n_segments)
        self.mode_cols = mode_column_names(self.n_modes)
        self.delta_f_cols = delta_flow_column_names(self.n_segments)
        self.n_train_windows: int = 0
        self.n_train_shards: int = 0
        self.accs: Dict[str, _WelfordAccumulator] = {
            "X_hist": _WelfordAccumulator(6),
            "P_0_ends": _WelfordAccumulator(2),
            "U_fut": _WelfordAccumulator(4),
            "P_ends_fut": _WelfordAccumulator(2),
            "mode_dP_bar": _WelfordAccumulator(1),
            "m0_eos": _WelfordAccumulator(1),
            "linepack_kg": _WelfordAccumulator(1),
            "mode_psi_all": _WelfordAccumulator(self.n_modes),
            "delta_F_all": _WelfordAccumulator(self.n_segments),
        }

    def update_from_shard_slabs(self, slabs: Mapping[str, np.ndarray]) -> None:
        if not slabs:
            return
        n_rows = int(slabs["m0_eos"].shape[0])
        if n_rows == 0:
            return
        x_2d = slabs["X_hist"].reshape(-1, 6)
        p0_2d = slabs["P_0_ends"].reshape(-1, 2)
        u_2d = slabs["U_fut"].reshape(-1, 4)
        pe_2d = slabs["P_ends_fut"].reshape(-1, 2)
        dp_1d = slabs["mode_dP_bar"].ravel()
        m0_1d = slabs["m0_eos"].ravel()
        lp_1d = slabs["linepack_kg"].ravel()
        # Reduce (C, W*L_F) contiguously along axis=1 (stride-1 AVX2 SIMD, zero transpose thrash!)
        mode_cm = slabs["mode_mwt"].reshape(self.n_modes, -1)
        n_m = int(mode_cm.shape[1])
        m_mean = mode_cm.mean(axis=1, dtype=np.float64)
        m_m2 = mode_cm.var(axis=1, dtype=np.float64) * float(n_m)
        m_min = mode_cm.min(axis=1).astype(np.float64)
        m_max = mode_cm.max(axis=1).astype(np.float64)
        m_step = max(1, n_m // 32_768)
        m_sub = np.ascontiguousarray(mode_cm[:, ::m_step].T, dtype=np.float32)

        df_cm = slabs["df_jwt"].reshape(self.n_segments, -1)
        n_f = int(df_cm.shape[1])
        f_mean = df_cm.mean(axis=1, dtype=np.float64)
        f_m2 = df_cm.var(axis=1, dtype=np.float64) * float(n_f)
        f_min = df_cm.min(axis=1).astype(np.float64)
        f_max = df_cm.max(axis=1).astype(np.float64)
        f_step = max(1, n_f // 32_768)
        f_sub = np.ascontiguousarray(df_cm[:, ::f_step].T, dtype=np.float32)

        with self._lock:
            self.n_train_windows += n_rows
            self.n_train_shards += 1
            self.accs["X_hist"].update(x_2d)
            self.accs["P_0_ends"].update(p0_2d)
            self.accs["U_fut"].update(u_2d)
            self.accs["P_ends_fut"].update(pe_2d)
            self.accs["mode_dP_bar"].update(dp_1d)
            self.accs["m0_eos"].update(m0_1d)
            self.accs["linepack_kg"].update(lp_1d)
            self.accs["mode_psi_all"].update_precomputed(n_m, m_mean, m_m2, m_min, m_max, m_sub)
            self.accs["delta_F_all"].update_precomputed(n_f, f_mean, f_m2, f_min, f_max, f_sub)

    def finalize(self, min_std: float = 1.0e-6) -> Dict[str, Any]:
        channel_labels: Dict[str, Tuple[str, ...]] = {
            "X_hist": ALLOWED_X_HIST_CHANNELS,
            "P_0_ends": ALLOWED_P_0_ENDS_CHANNELS,
            "U_fut": ALLOWED_U_FUT_CHANNELS,
            "P_ends_fut": ("P_in_true", "P_out_true"),
        }

        stats: Dict[str, Any] = {}
        for k in ("X_hist", "P_0_ends", "U_fut", "P_ends_fut"):
            entry = self.accs[k].finalize(scalar=False)
            entry["channels"] = list(channel_labels[k])
            stats[k] = entry
        for k in ("mode_dP_bar", "m0_eos", "linepack_kg"):
            stats[k] = self.accs[k].finalize(scalar=True)

        mode_vec = self.accs["mode_psi_all"].finalize(scalar=False)
        for m, col in enumerate(self.mode_cols):
            stats[col] = {
                "mean": float(mode_vec["mean"][m]),
                "std": float(mode_vec["std"][m]),
                "min": float(mode_vec["min"][m]),
                "max": float(mode_vec["max"][m]),
                "p01": float(mode_vec["p01"][m]),
                "p99": float(mode_vec["p99"][m]),
                "count": int(mode_vec["count"]),
            }

        df_vec = self.accs["delta_F_all"].finalize(scalar=False)
        for j, col in enumerate(self.delta_f_cols):
            stats[col] = {
                "mean": float(df_vec["mean"][j]),
                "std": float(df_vec["std"][j]),
                "min": float(df_vec["min"][j]),
                "max": float(df_vec["max"][j]),
                "p01": float(df_vec["p01"][j]),
                "p99": float(df_vec["p99"][j]),
                "count": int(df_vec["count"]),
            }

        low_variance_failures: List[str] = []
        nonfinite_failures: List[str] = []
        for key, entry in stats.items():
            means = np.atleast_1d(np.asarray(entry["mean"], dtype=np.float64))
            stds = np.atleast_1d(np.asarray(entry["std"], dtype=np.float64))
            if not np.all(np.isfinite(means)) or not np.all(np.isfinite(stds)):
                nonfinite_failures.append(key)
            for idx_c, s_val in enumerate(stds):
                if float(s_val) <= float(min_std):
                    low_variance_failures.append(
                        f"{key}[{idx_c}]={s_val:.3e}" if means.size > 1 else f"{key}={s_val:.3e}"
                    )

        if nonfinite_failures:
            raise ValueError(
                f"Non-finite normalization statistics detected in keys: {nonfinite_failures}"
            )
        if low_variance_failures:
            raise ValueError(
                f"Gate C.3 failure: feature standard deviation <= {min_std:.1e} detected "
                f"(rank-deficient or constant channel forbidden): {low_variance_failures[:10]}"
            )

        expected_keys_now = frozenset(
            (
                "X_hist",
                "P_0_ends",
                "U_fut",
                "P_ends_fut",
                "mode_dP_bar",
                *self.mode_cols,
                *self.delta_f_cols,
                "m0_eos",
                "linepack_kg",
            )
        )
        if set(stats.keys()) != set(expected_keys_now):
            raise AssertionError(
                f"Normalization key mismatch: missing={expected_keys_now - set(stats.keys())}, "
                f"extra={set(stats.keys()) - expected_keys_now}"
            )

        return {
            "schema_version": "sml-norm-v4.1",
            "source_split": "train",
            "n_train_windows": int(self.n_train_windows),
            "n_train_shards": int(self.n_train_shards),
            "min_std_threshold": float(min_std),
            "expected_tensor_keys": sorted(expected_keys_now),
            "stats": stats,
        }


class _SplitShardWriter:
    """Buffers extracted windows for one split and writes 64-128 MB Zstd PyArrow shards."""

    def __init__(
        self,
        split_dir: Path,
        schema: pa.Schema,
        *,
        L_H: int,
        L_F: int,
        n_modes: int,
        n_segments: int,
        row_group_size: int = 512,
        shard_target_mb: int = 96,
        compression_level: int = 1,
        executor: Optional[ThreadPoolExecutor] = None,
        train_norm_tracker: Optional[_TrainNormTracker] = None,
        write_semaphore: Optional[threading.BoundedSemaphore] = None,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.schema = schema
        self.L_H = int(L_H)
        self.L_F = int(L_F)
        self.n_modes = int(n_modes)
        self.n_segments = int(n_segments)
        self.row_group_size = int(row_group_size)
        self.compression_level = int(compression_level)
        self._executor = executor
        self._train_norm_tracker = train_norm_tracker
        self._write_semaphore = write_semaphore

        floats_per_win = (
            self.L_H * 6
            + 2
            + self.L_F * (4 + 2 + 1 + self.n_modes + self.n_segments + 1)
            + 1
        )
        est_compressed_bytes = max(4096.0, floats_per_win * 4.0 * 0.45)
        raw_max_win = max(
            self.row_group_size,
            int(round((float(shard_target_mb) * 1024.0 * 1024.0) / est_compressed_bytes)),
        )
        self.max_windows_per_shard = max(
            self.row_group_size,
            ((raw_max_win + self.row_group_size - 1) // self.row_group_size) * self.row_group_size,
        )

        self._buffer: List[Mapping[str, np.ndarray]] = []
        self._buffered_windows: int = 0
        self.shard_paths: List[Path] = []
        self._pending_futures: List[Any] = []
        self.total_windows: int = 0
        self.window_class_counts: Dict[str, int] = {k: 0 for k in WINDOW_CLASSES}

    def add(self, win_batch: Mapping[str, np.ndarray]) -> None:
        n_win = int(win_batch["t0_s"].shape[0])
        if n_win == 0:
            return
        self._buffer.append(win_batch)
        self._buffered_windows += n_win
        self.total_windows += n_win
        for cls_name in win_batch["window_class"]:
            cls_str = str(cls_name)
            self.window_class_counts[cls_str] = self.window_class_counts.get(cls_str, 0) + 1

        if self._buffered_windows >= self.max_windows_per_shard:
            self.flush()

    def _drain_completed(self) -> None:
        if not self._pending_futures:
            return
        still_pending: List[Any] = []
        for fut in self._pending_futures:
            if fut.done():
                fut.result()
            else:
                still_pending.append(fut)
        self._pending_futures = still_pending

    def flush(self) -> None:
        if not self._buffer:
            return
        self._drain_completed()
        chunks = self._buffer
        self._buffer = []
        self._buffered_windows = 0
        shard_idx = len(self.shard_paths)
        out_path = self.split_dir / f"shard_{shard_idx:04d}.parquet"
        self.shard_paths.append(out_path)

        use_semaphore = self._executor is not None and self._write_semaphore is not None

        def _build_and_write() -> Path:
            try:
                table, slabs = _window_chunks_to_arrays_and_table(
                    chunks,
                    self.schema,
                    L_H=self.L_H,
                    L_F=self.L_F,
                    n_modes=self.n_modes,
                    n_segments=self.n_segments,
                )
                chunks.clear()
                if self._train_norm_tracker is not None:
                    self._train_norm_tracker.update_from_shard_slabs(slabs)
                written = _write_shard_parquet(
                    table,
                    out_path,
                    row_group_size=self.row_group_size,
                    compression_level=self.compression_level,
                )
                del table
                del slabs
                pa.default_memory_pool().release_unused()
                return written
            finally:
                if use_semaphore:
                    assert self._write_semaphore is not None
                    self._write_semaphore.release()

        if self._executor is not None:
            if use_semaphore:
                assert self._write_semaphore is not None
                self._write_semaphore.acquire()
            try:
                self._pending_futures.append(self._executor.submit(_build_and_write))
            except BaseException:
                if use_semaphore:
                    assert self._write_semaphore is not None
                    self._write_semaphore.release()
                raise
        else:
            _build_and_write()

    def wait(self) -> None:
        for fut in self._pending_futures:
            fut.result()
        self._pending_futures.clear()


class _WelfordAccumulator:
    """Chan's parallel Welford online mean/variance (float64) + min/max + quantile reservoir."""

    def __init__(self, n_channels: int, max_quantile_samples: int = 32_768) -> None:
        self.n_channels = int(n_channels)
        self.max_quantile_samples = int(max_quantile_samples)
        self.count: int = 0
        self.mean = np.zeros(self.n_channels, dtype=np.float64)
        self.m2 = np.zeros(self.n_channels, dtype=np.float64)
        self.min_val = np.full(self.n_channels, np.inf, dtype=np.float64)
        self.max_val = np.full(self.n_channels, -np.inf, dtype=np.float64)
        self._sample_chunks: List[np.ndarray] = []
        self._sample_rows: int = 0

    def update_precomputed(
        self,
        n: int,
        b_mean: np.ndarray,
        b_m2: np.ndarray,
        b_min: np.ndarray,
        b_max: np.ndarray,
        sample_sub_2d: np.ndarray,
    ) -> None:
        """Merge pre-reduced contiguous batch stats (shape (n_channels,)) with zero strided scan."""
        if n <= 0:
            return
        if self.count == 0:
            self.count = int(n)
            self.mean = np.asarray(b_mean, dtype=np.float64)
            self.m2 = np.asarray(b_m2, dtype=np.float64)
            self.min_val = np.asarray(b_min, dtype=np.float64)
            self.max_val = np.asarray(b_max, dtype=np.float64)
        else:
            delta = b_mean - self.mean
            new_count = self.count + int(n)
            self.mean = self.mean + delta * (n / new_count)
            self.m2 = self.m2 + b_m2 + (delta * delta) * (self.count * n / new_count)
            self.min_val = np.minimum(self.min_val, b_min)
            self.max_val = np.maximum(self.max_val, b_max)
            self.count = new_count

        if self._sample_rows < self.max_quantile_samples and sample_sub_2d.shape[0] > 0:
            remaining = self.max_quantile_samples - self._sample_rows
            sub = np.asarray(sample_sub_2d[:remaining], dtype=np.float32)
            self._sample_chunks.append(sub)
            self._sample_rows += int(sub.shape[0])

    def update(self, batch_2d: np.ndarray) -> None:
        """Update stats with float32/float64 array of shape (N_samples, n_channels)."""
        arr = np.asarray(batch_2d)
        if arr.ndim == 1:
            arr = arr[:, None]
        n = int(arr.shape[0])
        if n == 0:
            return

        # Compute exact float64 mean & variance without materializing a float64 copy of arr.
        b_mean = np.asarray(arr.mean(axis=0, dtype=np.float64), dtype=np.float64)
        b_m2 = np.asarray(arr.var(axis=0, dtype=np.float64), dtype=np.float64) * float(n)
        b_min = np.asarray(arr.min(axis=0), dtype=np.float64)
        b_max = np.asarray(arr.max(axis=0), dtype=np.float64)

        if self.count == 0:
            self.count = n
            self.mean = b_mean
            self.m2 = b_m2
            self.min_val = b_min
            self.max_val = b_max
        else:
            delta = b_mean - self.mean
            new_count = self.count + n
            self.mean = self.mean + delta * (n / new_count)
            self.m2 = self.m2 + b_m2 + (delta * delta) * (self.count * n / new_count)
            self.min_val = np.minimum(self.min_val, b_min)
            self.max_val = np.maximum(self.max_val, b_max)
            self.count = new_count

        if self._sample_rows < self.max_quantile_samples:
            remaining = self.max_quantile_samples - self._sample_rows
            if n <= remaining:
                sub = np.asarray(arr, dtype=np.float32)
            else:
                step = max(1, n // max(1, remaining))
                sub = np.asarray(arr[::step][:remaining], dtype=np.float32)
            self._sample_chunks.append(sub)
            self._sample_rows += int(sub.shape[0])

    def finalize(self, scalar: bool = False) -> Dict[str, Any]:
        if self.count <= 0:
            raise ValueError("Cannot finalize Welford stats with zero samples.")
        var = self.m2 / float(self.count)
        std = np.sqrt(np.maximum(var, 0.0))

        if self._sample_chunks:
            sample_mat = (
                self._sample_chunks[0]
                if len(self._sample_chunks) == 1
                else np.concatenate(self._sample_chunks, axis=0)
            )
            n_s = sample_mat.shape[0]
            k01 = max(0, min(n_s - 1, int(round(0.01 * (n_s - 1)))))
            k99 = max(0, min(n_s - 1, int(round(0.99 * (n_s - 1)))))
            p01 = np.empty(self.n_channels, dtype=np.float64)
            p99 = np.empty(self.n_channels, dtype=np.float64)
            for c in range(self.n_channels):
                col = np.array(sample_mat[:, c], copy=True)
                part = np.partition(col, (k01, k99))
                p01[c] = float(part[k01])
                p99[c] = float(part[k99])
        else:
            p01 = self.min_val.copy()
            p99 = self.max_val.copy()

        if scalar and self.n_channels == 1:
            return {
                "mean": float(self.mean[0]),
                "std": float(std[0]),
                "min": float(self.min_val[0]),
                "max": float(self.max_val[0]),
                "p01": float(p01[0]),
                "p99": float(p99[0]),
                "count": int(self.count),
            }
        return {
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in std],
            "min": [float(x) for x in self.min_val],
            "max": [float(x) for x in self.max_val],
            "p01": [float(x) for x in p01],
            "p99": [float(x) for x in p99],
            "count": int(self.count),
        }


def compute_train_normalization(
    train_shard_paths: Sequence[Union[str, Path]],
    *,
    L_H: int = 13,
    L_F: int = 168,
    n_modes: int = N_INTERIOR_MODES,
    n_segments: int = N_SEGMENTS,
    min_std: float = 1.0e-6,
) -> Dict[str, Any]:
    """Compute online Welford mean/std/min/max/p01/p99 strictly over `shards/train/*.parquet` (§7.3).

    Hard-fails if any feature or any of the 38 interior modes has `std <= min_std`
    (forbidding silent 1e-8 clamping of rank-deficient modes).
    """
    del L_H, L_F  # inferred directly from FixedSizeList values
    paths = [Path(p) for p in sorted(train_shard_paths)]
    if not paths:
        raise ValueError("No train shards found to compute normalization.json.")

    mode_cols = mode_column_names(n_modes)
    delta_f_cols = delta_flow_column_names(n_segments)

    accs: Dict[str, _WelfordAccumulator] = {
        "X_hist": _WelfordAccumulator(6),
        "P_0_ends": _WelfordAccumulator(2),
        "U_fut": _WelfordAccumulator(4),
        "P_ends_fut": _WelfordAccumulator(2),
        "mode_dP_bar": _WelfordAccumulator(1),
        "m0_eos": _WelfordAccumulator(1),
        "linepack_kg": _WelfordAccumulator(1),
    }
    for col in mode_cols:
        accs[col] = _WelfordAccumulator(1)
    for col in delta_f_cols:
        accs[col] = _WelfordAccumulator(1)

    n_train_windows = 0
    tensor_cols = list(accs.keys())
    scalar_list_cols = ("mode_dP_bar", "linepack_kg", *mode_cols, *delta_f_cols)

    with ThreadPoolExecutor(max_workers=4) as norm_pool:
        for shard_path in paths:
            # Multi-threaded C++ PyArrow read across all columns of the shard.
            tbl = pq.read_table(shard_path, columns=tensor_cols, use_threads=True)
            n_rows = int(tbl.num_rows)
            if n_rows == 0:
                continue
            n_train_windows += n_rows

            for ch_name, width in (
                ("X_hist", 6),
                ("P_0_ends", 2),
                ("U_fut", 4),
                ("P_ends_fut", 2),
            ):
                for chunk in tbl.column(ch_name).chunks:
                    vals = chunk.values.to_numpy(zero_copy_only=False).reshape(-1, width)
                    accs[ch_name].update(vals)

            for chunk in tbl.column("m0_eos").chunks:
                accs["m0_eos"].update(chunk.to_numpy(zero_copy_only=False))

            def _update_scalar_col(col_name: str) -> None:
                acc = accs[col_name]
                for chunk in tbl.column(col_name).chunks:
                    acc.update(chunk.values.to_numpy(zero_copy_only=False))

            list(norm_pool.map(_update_scalar_col, scalar_list_cols))

        channel_labels: Dict[str, Tuple[str, ...]] = {
            "X_hist": ALLOWED_X_HIST_CHANNELS,
            "P_0_ends": ALLOWED_P_0_ENDS_CHANNELS,
            "U_fut": ALLOWED_U_FUT_CHANNELS,
            "P_ends_fut": ("P_in_true", "P_out_true"),
        }

        def _finalize_one(item: Tuple[str, _WelfordAccumulator]) -> Tuple[str, Dict[str, Any]]:
            key, acc = item
            return key, acc.finalize(scalar=(key not in channel_labels))

        finalized_entries = dict(norm_pool.map(_finalize_one, accs.items()))

    stats: Dict[str, Any] = {}
    low_variance_failures: List[str] = []
    nonfinite_failures: List[str] = []

    for key in accs.keys():
        entry = finalized_entries[key]
        if key in channel_labels:
            entry["channels"] = list(channel_labels[key])
            means = np.asarray(entry["mean"], dtype=np.float64)
            stds = np.asarray(entry["std"], dtype=np.float64)
            if not np.all(np.isfinite(means)) or not np.all(np.isfinite(stds)):
                nonfinite_failures.append(key)
            for idx_c, s_val in enumerate(stds):
                if float(s_val) <= float(min_std):
                    low_variance_failures.append(f"{key}[{idx_c}]={s_val:.3e}")
        else:
            if not (np.isfinite(entry["mean"]) and np.isfinite(entry["std"])):
                nonfinite_failures.append(key)
            if float(entry["std"]) <= float(min_std):
                low_variance_failures.append(f"{key}={entry['std']:.3e}")
        stats[key] = entry

    if nonfinite_failures:
        raise ValueError(
            f"Non-finite normalization statistics detected in keys: {nonfinite_failures}"
        )
    if low_variance_failures:
        raise ValueError(
            f"Gate C.3 failure: feature standard deviation <= {min_std:.1e} detected "
            f"(rank-deficient or constant channel forbidden): {low_variance_failures[:10]}"
        )

    expected_keys_now = frozenset(
        (
            "X_hist",
            "P_0_ends",
            "U_fut",
            "P_ends_fut",
            "mode_dP_bar",
            *mode_cols,
            *delta_f_cols,
            "m0_eos",
            "linepack_kg",
        )
    )
    if set(stats.keys()) != set(expected_keys_now):
        raise AssertionError(
            f"Normalization key mismatch: missing={expected_keys_now - set(stats.keys())}, "
            f"extra={set(stats.keys()) - expected_keys_now}"
        )

    return {
        "schema_version": "sml-norm-v4.1",
        "source_split": "train",
        "n_train_windows": int(n_train_windows),
        "n_train_shards": int(len(paths)),
        "min_std_threshold": float(min_std),
        "expected_tensor_keys": sorted(expected_keys_now),
        "stats": stats,
    }


def _iter_view_trajectories_fast(
    pool_dir: Path,
    view_id: str,
    *,
    splits: Optional[Sequence[str]] = None,
    include_ood: bool = True,
    columns: Optional[Sequence[str]] = PHASE2_REQUIRED_POOL_COLUMNS,
) -> Tuple[Any, Iterator[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]]:
    """Resolve a pinned Physics Pool view via `pool_io.py` and stream trajectories via whole-file reads.

    Reads only the required Phase-2 columns once per part-file with C++ multi-threaded PyArrow
    decompression, slicing scenario row groups directly in NumPy (zero PDE re-runs, ~5x faster
    than per-row-group seeks).
    """
    from . import pool_io

    resolved = pool_io.resolve_view(pool_dir, view_id)
    df = resolved.all_manifest_df if include_ood else resolved.manifest_df
    if splits is not None:
        split_set = {str(s) for s in splits}
        df = df[df["split"].isin(split_set)]

    req_cols = list(columns) if columns is not None else None

    def _gen() -> Iterator[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
        if df.empty:
            return
        if "abs_file_path" not in df.columns or "row_group_idx" not in df.columns:
            yield from pool_io.iter_view_trajectories(
                pool_dir,
                view_id,
                splits=list(splits) if splits is not None else None,
                include_ood=include_ood,
                columns=req_cols,
            )
            return

        groups = [
            (str(file_path), grp.sort_values("row_group_idx").to_dict(orient="records"))
            for file_path, grp in df.groupby("abs_file_path", sort=False)
        ]

        def _read_part_file(
            item: Tuple[str, List[Dict[str, Any]]]
        ) -> List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
            fpath, rows = item
            pf = pq.ParquetFile(fpath)
            avail = set(pf.schema_arrow.names)
            cols_to_read = [c for c in req_cols if c in avail] if req_cols is not None else None
            tbl = pf.read(columns=cols_to_read, use_threads=(len(groups) == 1))

            arrs: Dict[str, np.ndarray] = {}
            for col_name in tbl.column_names:
                col = tbl.column(col_name).combine_chunks()
                if pa.types.is_fixed_size_list(col.type):
                    width = int(col.type.list_size)
                    arrs[col_name] = col.values.to_numpy(zero_copy_only=False).reshape(-1, width)
                else:
                    arrs[col_name] = col.to_numpy(zero_copy_only=False)

            offsets = [0]
            for ri in range(pf.num_row_groups):
                offsets.append(offsets[-1] + int(pf.metadata.row_group(ri).num_rows))

            out_pairs: List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]] = []
            for row_dict in rows:
                ri = int(row_dict["row_group_idx"])
                s0, s1 = offsets[ri], offsets[ri + 1]
                traj = {c: v[s0:s1] for c, v in arrs.items()}
                out_pairs.append((row_dict, traj))
            del tbl
            return out_pairs

        if len(groups) > 1:
            max_prefetch = min(2, len(groups))
            with ThreadPoolExecutor(max_workers=max_prefetch) as read_pool:
                group_iter = iter(groups)
                pending = deque(
                    read_pool.submit(_read_part_file, item)
                    for _, item in zip(range(max_prefetch), group_iter)
                )
                while pending:
                    part_pairs = pending.popleft().result()
                    nxt = next(group_iter, None)
                    if nxt is not None:
                        pending.append(read_pool.submit(_read_part_file, nxt))
                    for pair in part_pairs:
                        yield pair
                    del part_pairs
        else:
            yield from _read_part_file(groups[0])

    return resolved, _gen()


def compile_projection(
    config_path: Optional[Union[str, Path, Mapping[str, Any], Phase2ProjectionConfig]],
    view_id: str,
    projection_tag: str,
    *,
    physics_pool_dir: Optional[Union[str, Path]] = None,
    projections_dir: Optional[Union[str, Path]] = None,
    trajectories_override: Optional[Iterable[Tuple[Mapping[str, Any], Mapping[str, np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """Compile a pinned Physics Pool view into Phase-2 ML shards with ZERO PDE re-runs (§7).

    Output directory: ``<projections_dir>/<view_id>__<projection_tag>/`` containing:
    - ``prepare_card.json``
    - ``modal_basis.npz``
    - ``normalization.json`` (Welford stats strictly over ``shards/train/*.parquet``)
    - ``shards/{train,val,test,ood_*}/shard_0000.parquet``
    """
    t_start = time.perf_counter()

    if isinstance(config_path, Phase2ProjectionConfig):
        cfg = config_path
    elif isinstance(config_path, Mapping):
        cfg = Phase2ProjectionConfig.from_dict(config_path)
    elif config_path is None:
        cfg = Phase2ProjectionConfig()
    else:
        cfg = Phase2ProjectionConfig.from_yaml(config_path)

    pool_dir = Path(physics_pool_dir if physics_pool_dir is not None else cfg.physics_pool_dir)
    proj_root = Path(projections_dir if projections_dir is not None else cfg.projections_dir)
    proj_dir = proj_root / f"{view_id}__{projection_tag}"
    shards_root = proj_dir / "shards"
    shards_root.mkdir(parents=True, exist_ok=True)

    view_lineage: Dict[str, Any] = {}
    resolved_view = None
    cached_items: Optional[List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = None

    # 1. Construct or fit the 38-mode interior spatial basis.
    singular_values: Optional[np.ndarray] = None
    basis_source_split = "analytical"

    if cfg.modal_basis == "dst_i_orthonormal":
        psi_basis = build_dst1_interior_basis(cfg.n_nodes)
    elif cfg.modal_basis == "train_pod_svd":
        basis_source_split = "train"
        train_residuals: List[np.ndarray] = []
        if trajectories_override is not None:
            cached_items = [(dict(m), dict(t)) for m, t in trajectories_override]
            train_iter = (
                (m, t) for m, t in cached_items if str(m.get("split", "train")) == "train"
            )
        else:
            resolved_view, train_iter = _iter_view_trajectories_fast(
                pool_dir, view_id, splits=["train"], include_ood=False
            )
        for _, traj in train_iter:
            traj_c = coarsen_trajectory_telescoping(
                traj, cadence_s=cfg.cadence_s, base_cadence_s=cfg.base_cadence_s
            )
            r_int = compute_chord_residual(traj_c["P_node_bar"])[:, 1:-1]
            train_residuals.append(r_int)
        if not train_residuals:
            raise ValueError("Cannot fit train_pod_svd modal basis: no train trajectories found.")
        psi_basis, singular_values = fit_train_pod_svd_basis(
            np.concatenate(train_residuals, axis=0)
        )
    else:
        raise ValueError(f"Unsupported modal_basis: {cfg.modal_basis!r}")

    modal_basis_path = save_modal_basis(
        proj_dir / "modal_basis.npz",
        psi_basis,
        basis_type=cfg.modal_basis,
        singular_values=singular_values,
        source_split=basis_source_split,
    )

    # 2. Stream all trajectories from the pinned view (zero PDE re-runs) and write split shards
    #    using a C++ GIL-releasing thread pool for concurrent Zstd shard serialization.
    if trajectories_override is not None:
        all_iter: Iterable[Tuple[Mapping[str, Any], Mapping[str, np.ndarray]]] = (
            cached_items if cached_items is not None else trajectories_override
        )
    else:
        resolved_view, all_iter = _iter_view_trajectories_fast(
            pool_dir, view_id, splits=None, include_ood=True
        )
        view_lineage = {
            "campaigns": list(getattr(resolved_view, "campaigns", [])),
            "ood_packs": list(getattr(resolved_view, "ood_packs", [])),
            "view_metadata": getattr(resolved_view, "view_metadata", {}),
        }

    shard_schema = build_phase2_shard_schema(
        L_H=cfg.lookback_knots_lh,
        L_F=cfg.forecast_knots_lf,
        n_modes=cfg.n_interior_modes,
        n_segments=cfg.n_segments,
        metadata={
            "sml.view_id": str(view_id),
            "sml.projection_tag": str(projection_tag),
            "sml.cadence_s": str(cfg.cadence_s),
            "sml.modal_basis": str(cfg.modal_basis),
        },
    )

    writers: Dict[str, _SplitShardWriter] = {}
    n_scenarios_by_split: Dict[str, int] = {}
    n_scenarios_total = 0
    train_norm_tracker = _TrainNormTracker(
        n_modes=cfg.n_interior_modes,
        n_segments=cfg.n_segments,
    )

    max_io_workers = 2
    write_semaphore = threading.BoundedSemaphore(max_io_workers)
    with ThreadPoolExecutor(max_workers=max_io_workers) as io_pool:
        for meta_row, traj_900s in all_iter:
            split_name = str(meta_row.get("split", "train"))
            if split_name not in writers:
                writers[split_name] = _SplitShardWriter(
                    shards_root / split_name,
                    shard_schema,
                    L_H=cfg.lookback_knots_lh,
                    L_F=cfg.forecast_knots_lf,
                    n_modes=cfg.n_interior_modes,
                    n_segments=cfg.n_segments,
                    row_group_size=cfg.row_group_size,
                    shard_target_mb=cfg.shard_target_mb,
                    compression_level=cfg.zstd_compression_level,
                    executor=io_pool,
                    train_norm_tracker=(train_norm_tracker if split_name == "train" else None),
                    write_semaphore=write_semaphore,
                )
                n_scenarios_by_split[split_name] = 0
            win_batch = extract_windows_from_trajectory(
                traj_900s,
                meta_row,
                psi_basis,
                cfg,
                split=split_name,
            )
            writers[split_name].add(win_batch)
            n_scenarios_by_split[split_name] += 1
            n_scenarios_total += 1

        for writer in writers.values():
            writer.flush()
        for writer in writers.values():
            writer.wait()

    if "train" not in writers or not writers["train"].shard_paths:
        raise ValueError(
            f"Projection compile for view {view_id!r} produced zero train shards."
        )

    # 3. Finalize online Welford normalization strictly over flushed train shard buffers
    #    (bit-for-bit equivalent to scanning shards/train/*.parquet without redundant disk re-read).
    normalization = train_norm_tracker.finalize(min_std=cfg.min_normalized_feature_std)
    norm_path = proj_dir / "normalization.json"
    norm_path.write_text(json.dumps(normalization, indent=2), encoding="utf-8")

    compile_wall_s = float(time.perf_counter() - t_start)
    compile_s_per_1000 = (
        compile_wall_s * (1000.0 / float(n_scenarios_total))
        if n_scenarios_total > 0
        else 0.0
    )

    n_windows_by_split = {sp: w.total_windows for sp, w in writers.items()}
    n_shards_by_split = {sp: len(w.shard_paths) for sp, w in writers.items()}
    window_class_by_split = {sp: w.window_class_counts for sp, w in writers.items()}
    shard_files_by_split = {
        sp: [str(p.relative_to(proj_dir)) for p in w.shard_paths]
        for sp, w in writers.items()
    }

    ortho_err = float(np.max(np.abs(psi_basis.T @ psi_basis - np.eye(cfg.n_interior_modes))))

    prepare_card: Dict[str, Any] = {
        "schema_version": "sml-prepare-card-v4.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "view_id": str(view_id),
        "projection_tag": str(projection_tag),
        "projection_dir": str(proj_dir),
        "physics_pool_dir": str(pool_dir),
        "config": cfg.to_dict(),
        "modal_basis": {
            "basis_type": cfg.modal_basis,
            "n_nodes": cfg.n_nodes,
            "n_modes": cfg.n_interior_modes,
            "orthonormality_err": ortho_err,
            "source_split": basis_source_split,
            "path": str(modal_basis_path.relative_to(proj_dir)),
        },
        "normalization_path": str(norm_path.relative_to(proj_dir)),
        "splits": sorted(writers.keys()),
        "counts": {
            "n_scenarios_total": int(n_scenarios_total),
            "n_scenarios_by_split": n_scenarios_by_split,
            "n_windows_total": int(sum(n_windows_by_split.values())),
            "n_windows_by_split": n_windows_by_split,
            "n_shards_by_split": n_shards_by_split,
            "window_class_counts_by_split": window_class_by_split,
        },
        "shard_files": shard_files_by_split,
        "performance": {
            "compile_wall_s": compile_wall_s,
            "compile_s_per_1000_scenarios": compile_s_per_1000,
            "n_pde_reruns": 0,
        },
        "view_lineage": view_lineage,
    }
    card_path = proj_dir / "prepare_card.json"
    card_path.write_text(json.dumps(prepare_card, indent=2), encoding="utf-8")

    return {
        "projection_dir": str(proj_dir),
        "prepare_card_path": str(card_path),
        "modal_basis_path": str(modal_basis_path),
        "normalization_path": str(norm_path),
        "prepare_card": prepare_card,
    }


def _col_fsl_numpy(col: pa.ChunkedArray) -> np.ndarray:
    """Fast zero-copy extraction of a FixedSizeList<float32> column values array."""
    if col.num_chunks == 1:
        return col.chunk(0).values.to_numpy(zero_copy_only=False)
    return col.combine_chunks().values.to_numpy(zero_copy_only=False)


def _col_prim_numpy(col: pa.ChunkedArray) -> np.ndarray:
    if col.num_chunks == 1:
        return col.chunk(0).to_numpy(zero_copy_only=False)
    return col.combine_chunks().to_numpy(zero_copy_only=False)


def _decode_row_group_dict(
    rg: pa.Table,
    *,
    L_H: int,
    L_F: int,
    n_modes: int,
    n_segments: int,
    return_packed: bool,
    return_metadata: bool,
) -> Dict[str, Any]:
    """Decode one PyArrow row group into contiguous PyTorch tensors (and optional metadata)."""
    n_rows = int(rg.num_rows)
    present = set(rg.column_names)

    def _fsl_tensor(col_name: str, shape: Tuple[int, ...]) -> torch.Tensor:
        arr = _col_fsl_numpy(rg.column(col_name))
        return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True).reshape(shape))

    data: Dict[str, Any] = {}
    if "X_hist" in present:
        data["X_hist"] = _fsl_tensor("X_hist", (n_rows, L_H, 6))
    if "P_0_ends" in present:
        data["P_0_ends"] = _fsl_tensor("P_0_ends", (n_rows, 2))
    if "U_fut" in present:
        data["U_fut"] = _fsl_tensor("U_fut", (n_rows, L_F, 4))
    if "P_ends_fut" in present:
        data["P_ends_fut"] = _fsl_tensor("P_ends_fut", (n_rows, L_F, 2))
    if "mode_dP_bar" in present:
        data["mode_dP_bar"] = _fsl_tensor("mode_dP_bar", (n_rows, L_F, 1))
    if "m0_eos" in present:
        data["m0_eos"] = torch.from_numpy(
            np.array(_col_prim_numpy(rg.column("m0_eos")), dtype=np.float32, copy=True).reshape(n_rows, 1)
        )
    if "linepack_kg" in present:
        data["linepack_kg"] = _fsl_tensor("linepack_kg", (n_rows, L_F, 1))

    mode_cols = mode_column_names(n_modes)
    delta_f_cols = delta_flow_column_names(n_segments)

    if return_packed:
        if all(c in present for c in mode_cols):
            # Stack contiguously along axis 0 (zero striding) then permute -> contiguous once.
            stacked_m = np.stack(
                [_col_fsl_numpy(rg.column(c)).reshape(n_rows, L_F) for c in mode_cols],
                axis=0,
            )
            data["mode_psi"] = torch.from_numpy(stacked_m).permute(1, 2, 0).contiguous()

        if all(c in present for c in delta_f_cols):
            stacked_f = np.stack(
                [_col_fsl_numpy(rg.column(c)).reshape(n_rows, L_F) for c in delta_f_cols],
                axis=0,
            )
            data["delta_F_seg"] = torch.from_numpy(stacked_f).permute(1, 2, 0).contiguous()
    else:
        for col in mode_cols:
            if col in present:
                data[col] = _fsl_tensor(col, (n_rows, L_F))
        for col in delta_f_cols:
            if col in present:
                data[col] = _fsl_tensor(col, (n_rows, L_F))

    if return_metadata:
        if "scenario_id" in present:
            data["scenario_id"] = rg.column("scenario_id").to_pylist()
        if "seed_hex" in present:
            data["seed_hex"] = rg.column("seed_hex").to_pylist()
        if "t0_s" in present:
            data["t0_s"] = torch.from_numpy(
                np.array(_col_prim_numpy(rg.column("t0_s")), dtype=np.int32, copy=True)
            )
        if "a_tau" in present:
            data["a_tau"] = torch.from_numpy(
                np.array(_col_prim_numpy(rg.column("a_tau")), dtype=np.float64, copy=True)
            )
        if "window_class" in present:
            data["window_class"] = rg.column("window_class").to_pylist()
        for fcol in ("alpha_eps", "k_c", "eps_drift_kg_s"):
            if fcol in present:
                data[fcol] = torch.from_numpy(
                    np.array(_col_prim_numpy(rg.column(fcol)), dtype=np.float32, copy=True)
                )

    return data


def _dataloader_worker_init(_worker_id: int) -> None:
    """Prevent OpenMP/PyArrow thread oversubscription across DataLoader workers."""
    torch.set_num_threads(1)


class ShardDataset(Dataset):
    """High-throughput PyTorch Dataset over Phase-2 Zstd Parquet shards with row-group caching.

    Designed for pairing with ``FileLocalShuffleSampler`` so each worker reads its assigned
    row groups (512 windows each) once in C++ PyArrow and serves slices in O(1).
    """

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        *,
        return_packed: bool = True,
        return_metadata: bool = False,
        max_cached_row_groups: int = 4,
        columns: Optional[Sequence[str]] = None,
        use_arrow_threads: bool = False,
    ) -> None:
        self.shard_paths: List[str] = [str(Path(p)) for p in sorted(shard_paths)]
        if not self.shard_paths:
            raise ValueError("ShardDataset requires at least one shard Parquet file.")
        self.return_packed = bool(return_packed)
        self.return_metadata = bool(return_metadata)
        self.max_cached_row_groups = max(1, int(max_cached_row_groups))
        self.use_arrow_threads = bool(use_arrow_threads)

        # Inspect Parquet footers once (no data reads); picklable across DataLoader workers.
        self._rg_index: List[Tuple[int, int, int, int]] = []  # (shard_idx, rg_idx, start_row, n_rows)
        self._shard_row_groups: List[List[Tuple[int, int]]] = []  # per shard: [(global_start, n_rows)]
        self.L_H: int = 13
        self.L_F: int = 168
        self.n_modes: int = N_INTERIOR_MODES
        self.n_segments: int = N_SEGMENTS

        cursor = 0
        for s_idx, sp in enumerate(self.shard_paths):
            pf = pq.ParquetFile(sp)
            if s_idx == 0:
                meta = pf.schema_arrow.metadata or {}
                self.L_H = int(meta.get(b"sml.lookback_lh", b"13").decode("utf-8"))
                self.L_F = int(meta.get(b"sml.forecast_lf", b"168").decode("utf-8"))
                self.n_modes = int(meta.get(b"sml.n_modes", str(N_INTERIOR_MODES).encode()).decode("utf-8"))
                self.n_segments = int(meta.get(b"sml.n_segments", str(N_SEGMENTS).encode()).decode("utf-8"))
            rgs_for_shard: List[Tuple[int, int]] = []
            for rg_idx in range(pf.num_row_groups):
                n_rows = int(pf.metadata.row_group(rg_idx).num_rows)
                if n_rows > 0:
                    self._rg_index.append((s_idx, rg_idx, cursor, n_rows))
                    rgs_for_shard.append((cursor, n_rows))
                    cursor += n_rows
            self._shard_row_groups.append(rgs_for_shard)

        self._total_rows: int = cursor
        self._rg_starts = np.array([entry[2] for entry in self._rg_index], dtype=np.int64)

        if columns is not None:
            self._read_columns: Optional[List[str]] = list(columns)
        else:
            cols = [
                "X_hist",
                "P_0_ends",
                "U_fut",
                "P_ends_fut",
                "mode_dP_bar",
                *mode_column_names(self.n_modes),
                *delta_flow_column_names(self.n_segments),
                "m0_eos",
                "linepack_kg",
            ]
            if self.return_metadata:
                cols.extend(SHARD_METADATA_COLUMNS)
            self._read_columns = cols

        # Lazy per-process caches (kept empty before fork/spawn).
        self._pf_cache: Dict[int, pq.ParquetFile] = {}
        self._rg_cache: OrderedDict[Tuple[int, int], Dict[str, Any]] = OrderedDict()
        self._worker_threads_set: bool = False

    @classmethod
    def from_projection_dir(
        cls,
        projection_dir: Union[str, Path],
        split: str = "train",
        **kwargs: Any,
    ) -> "ShardDataset":
        split_dir = Path(projection_dir) / "shards" / split
        shards = sorted(split_dir.glob("shard_*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No shards found under {split_dir}")
        return cls(shards, **kwargs)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_pf_cache"] = {}
        state["_rg_cache"] = OrderedDict()
        state["_worker_threads_set"] = False
        return state

    def __len__(self) -> int:
        return self._total_rows

    def _get_row_group(self, shard_idx: int, rg_idx: int) -> Dict[str, Any]:
        if not self._worker_threads_set:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._worker_threads_set = True

        cache_key = (shard_idx, rg_idx)
        cached = self._rg_cache.get(cache_key)
        if cached is not None:
            self._rg_cache.move_to_end(cache_key)
            return cached

        pf = self._pf_cache.get(shard_idx)
        if pf is None:
            pf = pq.ParquetFile(self.shard_paths[shard_idx])
            self._pf_cache[shard_idx] = pf

        rg_table = pf.read_row_group(
            rg_idx,
            columns=self._read_columns,
            use_threads=self.use_arrow_threads,
        )
        decoded = _decode_row_group_dict(
            rg_table,
            L_H=self.L_H,
            L_F=self.L_F,
            n_modes=self.n_modes,
            n_segments=self.n_segments,
            return_packed=self.return_packed,
            return_metadata=self.return_metadata,
        )
        self._rg_cache[cache_key] = decoded
        while len(self._rg_cache) > self.max_cached_row_groups:
            self._rg_cache.popitem(last=False)
        return decoded

    def fetch_batch(self, indices: Sequence[int]) -> Dict[str, Any]:
        """Vectorized batch fetch (zero torch.stack overhead when indices share one row group)."""
        if not indices:
            return {}
        first = int(indices[0])
        if first < 0:
            first += self._total_rows
        pos = int(np.searchsorted(self._rg_starts, first, side="right")) - 1
        shard_idx, rg_idx, start_row, n_rows = self._rg_index[pos]
        end_row = start_row + n_rows

        norm_idx = [i + self._total_rows if i < 0 else i for i in indices]
        if all(start_row <= i < end_row for i in norm_idx):
            block = self._get_row_group(shard_idx, rg_idx)
            loc = [i - start_row for i in norm_idx]
            loc_t = torch.tensor(loc, dtype=torch.long)
            out: Dict[str, Any] = {}
            for k, v in block.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.index_select(0, loc_t)
                else:
                    out[k] = [v[j] for j in loc]
            return out

        # Fallback across row-group boundary: assemble per-key cleanly.
        samples = [self[i] for i in norm_idx]
        keys = samples[0].keys()
        out_mixed: Dict[str, Any] = {}
        for k in keys:
            v0 = samples[0][k]
            if isinstance(v0, torch.Tensor):
                out_mixed[k] = torch.stack([s[k] for s in samples], dim=0)
            else:
                out_mixed[k] = [s[k] for s in samples]
        return out_mixed

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += self._total_rows
        if idx < 0 or idx >= self._total_rows:
            raise IndexError(f"Index {idx} out of range for ShardDataset of length {self._total_rows}")
        pos = int(np.searchsorted(self._rg_starts, idx, side="right")) - 1
        shard_idx, rg_idx, start_row, _ = self._rg_index[pos]
        local_idx = idx - start_row
        block = self._get_row_group(shard_idx, rg_idx)
        return {k: v[local_idx] for k, v in block.items()}


class _BatchedShardDataset(Dataset):
    """Internal wrapper using `ShardDataset.fetch_batch` via PyTorch `__getitems__`."""

    def __init__(self, base: ShardDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.base[idx]

    def __getitems__(self, indices: Sequence[int]) -> Dict[str, Any]:
        return self.base.fetch_batch(indices)


def _identity_collate(batch: Any) -> Any:
    return batch


class FileLocalShuffleSampler(Sampler[int]):
    """Shuffles shard order, row-group order inside each shard, and row order inside each row group.

    Partitions row groups into ``num_buckets`` worker-aligned buckets and interleaves
    ``chunk_size`` indices at a time so each PyTorch DataLoader worker caches only its
    own row groups with zero cross-worker disk thrashing.
    """

    def __init__(
        self,
        dataset: ShardDataset,
        *,
        seed: int = 0,
        shuffle: bool = True,
        epoch: int = 0,
        num_buckets: int = 4,
        chunk_size: int = 256,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = int(epoch)
        self.num_buckets = max(1, int(num_buckets))
        self.chunk_size = max(1, int(chunk_size))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            yield from range(len(self.dataset))
            return

        rng = np.random.default_rng(self.seed + self.epoch)
        n_shards = len(self.dataset._shard_row_groups)
        shard_order = rng.permutation(n_shards)

        rg_spans: List[Tuple[int, int]] = []
        for s_idx in shard_order:
            rgs = self.dataset._shard_row_groups[int(s_idx)]
            rg_order = rng.permutation(len(rgs))
            for rg_pos in rg_order:
                rg_spans.append(rgs[int(rg_pos)])

        n_b = min(self.num_buckets, max(1, len(rg_spans)))
        if n_b == 1:
            for start_row, n_rows in rg_spans:
                local_perm = rng.permutation(n_rows) + start_row
                for idx in local_perm.tolist():
                    yield idx
            return

        buckets: List[List[np.ndarray]] = [[] for _ in range(n_b)]
        for i_rg, (start_row, n_rows) in enumerate(rg_spans):
            buckets[i_rg % n_b].append(rng.permutation(n_rows) + start_row)

        flat_buckets = [
            np.concatenate(b) if b else np.empty(0, dtype=np.int64) for b in buckets
        ]
        ptrs = [0] * n_b
        chunk = self.chunk_size
        while any(ptrs[b] < len(flat_buckets[b]) for b in range(n_b)):
            for b in range(n_b):
                p = ptrs[b]
                arr = flat_buckets[b]
                if p < len(arr):
                    sl = arr[p : p + chunk]
                    ptrs[b] = p + len(sl)
                    for idx in sl.tolist():
                        yield idx


def create_shard_dataloader(
    dataset: ShardDataset,
    *,
    batch_size: int = 64,
    num_workers: int = 4,
    seed: int = 0,
    shuffle: bool = True,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: int = 2,
    use_batched_fetch: bool = True,
) -> DataLoader:
    """Construct a tuned PyTorch DataLoader paired with FileLocalShuffleSampler (Gate D >= 3,000 win/s)."""
    eff_buckets = max(1, int(num_workers)) if num_workers > 0 else 1
    sampler = FileLocalShuffleSampler(
        dataset,
        seed=seed,
        shuffle=shuffle,
        num_buckets=eff_buckets,
        chunk_size=int(batch_size),
    )
    use_persist = (num_workers > 0) if persistent_workers is None else bool(persistent_workers)
    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "sampler": sampler,
        "num_workers": int(num_workers),
        "worker_init_fn": _dataloader_worker_init if num_workers > 0 else None,
        "persistent_workers": use_persist if num_workers > 0 else False,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
    if use_batched_fetch:
        return DataLoader(_BatchedShardDataset(dataset), collate_fn=_identity_collate, **kwargs)
    return DataLoader(dataset, **kwargs)


def load_shard_arrays(
    shard_paths: Sequence[Union[str, Path]],
    *,
    columns: Optional[Sequence[str]] = None,
    max_windows: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Load Phase-2 shard columns directly into contiguous NumPy arrays (for baselines/audits)."""
    paths = [Path(p) for p in sorted(shard_paths)]
    if not paths:
        raise FileNotFoundError("No shard files provided to load_shard_arrays.")

    pf0 = pq.ParquetFile(paths[0])
    meta = pf0.schema_arrow.metadata or {}
    L_H = int(meta.get(b"sml.lookback_lh", b"13").decode("utf-8"))
    L_F = int(meta.get(b"sml.forecast_lf", b"168").decode("utf-8"))

    req_cols = list(columns) if columns is not None else [f.name for f in pf0.schema_arrow]
    tables: List[pa.Table] = []
    collected = 0
    for sp in paths:
        pf = pq.ParquetFile(sp)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx, columns=req_cols)
            if max_windows is not None and collected + rg.num_rows > max_windows:
                rg = rg.slice(0, max_windows - collected)
            tables.append(rg)
            collected += rg.num_rows
            if max_windows is not None and collected >= max_windows:
                break
        if max_windows is not None and collected >= max_windows:
            break

    full = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    n_rows = int(full.num_rows)
    out: Dict[str, np.ndarray] = {}
    for col_name in req_cols:
        col = full.column(col_name).combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            flat = col.values.to_numpy(zero_copy_only=False)
            if col_name == "X_hist":
                out[col_name] = flat.reshape(n_rows, L_H, 6)
            elif col_name == "P_0_ends":
                out[col_name] = flat.reshape(n_rows, 2)
            elif col_name == "U_fut":
                out[col_name] = flat.reshape(n_rows, L_F, 4)
            elif col_name == "P_ends_fut":
                out[col_name] = flat.reshape(n_rows, L_F, 2)
            else:
                out[col_name] = flat.reshape(n_rows, L_F)
        elif pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            out[col_name] = np.asarray(col.to_pylist(), dtype=object)
        else:
            out[col_name] = col.to_numpy(zero_copy_only=False)
    return out

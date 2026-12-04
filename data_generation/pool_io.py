"""
SPEC-DG-V4.1 Section 6: Phase-1 Physics Pool Layout, PyArrow Trajectory Schema
(`sml-pool-traj-v4`), Hive-Partitioned Writers, Manifest & Rejection Ledgers,
Append-Only Pool Registry, Declarative View Resolver, `%02d` Unnesting, and
Post-QA Read-Only Sealing (`chmod -R a-w`).

Standardized strictly on `pyarrow >= 15.0` with `BYTE_STREAM_SPLIT` encoding
on all float64 value columns (including FixedSizeList element leaves) and
`compression="zstd"`, `compression_level=5`. Zero `fastparquet` dependencies.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from packaging.version import Version

MIN_PYARROW_VERSION = Version("15.0.0")
if Version(pa.__version__) < MIN_PYARROW_VERSION:
    raise RuntimeError(
        f"SPEC-DG-V4.1 requires pyarrow >= {MIN_PYARROW_VERSION} (found {pa.__version__})."
    )

TRAJECTORY_SCHEMA_ID: str = "sml-pool-traj-v4"
REGISTRY_SCHEMA_VERSION: str = "sml-pool-registry-v4.1"
VIEW_SCHEMA_VERSION: str = "sml-pool-view-v4.1"

DEFAULT_N_NODES: int = 40
DEFAULT_CADENCE_S: int = 900
DEFAULT_ROW_GROUP_SIZE: int = 961
DEFAULT_SHARD_SCENARIOS_PER_FILE: int = 64

REQUIRED_FOOTER_METADATA_KEYS: Tuple[bytes, ...] = (
    b"sml.schema_id",
    b"sml.cadence_s",
    b"sml.quadrature",
    b"sml.cap_policy",
    b"sml.engine_git_sha",
    b"sml.pvt_sha256",
)

# All float64 leaf column paths in `sml-pool-traj-v4` receiving BYTE_STREAM_SPLIT
TRAJECTORY_FLOAT64_SCALAR_COLS: Tuple[str, ...] = (
    "P_in_bar",
    "P_out_bar",
    "m_in_inst_kg_s",
    "m_out_inst_kg_s",
    "T_in_inst_K",
    "T_out_inst_K",
    "m_in_quad_kg_s",
    "m_out_quad_kg_s",
    "T_in_quad_K",
    "T_out_quad_K",
    "P_in_quad_bar",
    "P_out_quad_bar",
    "linepack_eos_kg",
    "linepack_baro_kg",
    "linepack_flow_kg",
    "m_steady_ref_kg",
)

TRAJECTORY_LIST_COLS: Tuple[str, ...] = (
    "P_node_bar",
    "F_seg_kg_s",
    "T_node_K",
)

TRAJECTORY_BSS_COLUMNS: List[str] = list(TRAJECTORY_FLOAT64_SCALAR_COLS) + [
    f"{col}.list.element" for col in TRAJECTORY_LIST_COLS
]

TRAJECTORY_DICT_COLUMNS: List[str] = ["scenario_id", "campaign_id"]


# ---------------------------------------------------------------------------
# Explicit PyArrow Schemas (§6.2)
# ---------------------------------------------------------------------------


def build_trajectory_schema(
    *,
    n_nodes: int = DEFAULT_N_NODES,
    cadence_s: int = DEFAULT_CADENCE_S,
    quadrature: str = "gauss_legendre_16pt",
    cap_policy: str = "inlet",
    engine_git_sha: str = "unknown",
    pvt_sha256: str = "unknown",
) -> pa.Schema:
    """
    Build the self-describing `sml-pool-traj-v4` PyArrow schema with required
    footer metadata keys (SPEC-DG-V4.1 §6.2).
    """
    n_nodes = int(n_nodes)
    n_seg = n_nodes - 1
    metadata = {
        b"sml.schema_id": TRAJECTORY_SCHEMA_ID.encode("utf-8"),
        b"sml.cadence_s": str(int(cadence_s)).encode("utf-8"),
        b"sml.quadrature": str(quadrature).encode("utf-8"),
        b"sml.cap_policy": str(cap_policy).encode("utf-8"),
        b"sml.engine_git_sha": str(engine_git_sha).encode("utf-8"),
        b"sml.pvt_sha256": str(pvt_sha256).encode("utf-8"),
    }
    fields = [
        # Identity & exact clock
        pa.field("scenario_id", pa.dictionary(pa.int16(), pa.string()), nullable=False),
        pa.field("campaign_id", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("step_idx", pa.int16(), nullable=False),
        pa.field("t_s", pa.int32(), nullable=False),
        pa.field("is_steady_prefix", pa.bool_(), nullable=False),
        # Instantaneous true station boundaries (float64)
        pa.field("P_in_bar", pa.float64(), nullable=False),
        pa.field("P_out_bar", pa.float64(), nullable=False),
        pa.field("m_in_inst_kg_s", pa.float64(), nullable=False),
        pa.field("m_out_inst_kg_s", pa.float64(), nullable=False),
        pa.field("T_in_inst_K", pa.float64(), nullable=False),
        pa.field("T_out_inst_K", pa.float64(), nullable=False),
        # Exact 900 s backward-quadrature station averages (float64)
        pa.field("m_in_quad_kg_s", pa.float64(), nullable=False),
        pa.field("m_out_quad_kg_s", pa.float64(), nullable=False),
        pa.field("T_in_quad_K", pa.float64(), nullable=False),
        pa.field("T_out_quad_K", pa.float64(), nullable=False),
        pa.field("P_in_quad_bar", pa.float64(), nullable=False),
        pa.field("P_out_quad_bar", pa.float64(), nullable=False),
        # Full spatial state (FixedSizeList<float64>)
        pa.field("P_node_bar", pa.list_(pa.float64(), n_nodes), nullable=False),
        pa.field("F_seg_kg_s", pa.list_(pa.float64(), n_seg), nullable=False),
        pa.field("T_node_K", pa.list_(pa.float64(), n_nodes), nullable=False),
        # Conservation & recovery auditing
        pa.field("linepack_eos_kg", pa.float64(), nullable=False),
        pa.field("linepack_baro_kg", pa.float64(), nullable=False),
        pa.field("linepack_flow_kg", pa.float64(), nullable=False),
        pa.field("m_steady_ref_kg", pa.float64(), nullable=False),
        pa.field("recovery_95_flag", pa.bool_(), nullable=False),
    ]
    return pa.schema(fields, metadata=metadata)


TRAJECTORY_SCHEMA_V4: pa.Schema = build_trajectory_schema()


MANIFEST_SCHEMA_V4: pa.Schema = pa.schema(
    [
        pa.field("scenario_id", pa.string(), nullable=False),
        pa.field("campaign_id", pa.string(), nullable=False),
        pa.field("sobol_idx", pa.int32(), nullable=False),
        pa.field("seed_hex", pa.string(), nullable=False),
        pa.field("alpha_eps", pa.float64(), nullable=False),
        pa.field("k_c", pa.float64(), nullable=False),
        pa.field("lhs_eps_drift_prior_kg_s", pa.float64(), nullable=False),
        pa.field("p_anchor_bar", pa.float64(), nullable=False),
        pa.field("m_ss_kg_s", pa.float64(), nullable=False),
        pa.field("m_max_feasible_kg_s", pa.float64(), nullable=False),
        pa.field("p_out_steady_bar", pa.float64(), nullable=False),
        pa.field("dT_season_K", pa.float64(), nullable=False),
        pa.field("alpha_T_diurnal", pa.float64(), nullable=False),
        pa.field("T_in_base_K", pa.float64(), nullable=False),
        pa.field("T_out_base_K", pa.float64(), nullable=False),
        pa.field("event_family", pa.string(), nullable=False),
        pa.field("history_pattern", pa.string(), nullable=False),
        pa.field("thermal_regime", pa.string(), nullable=False),
        pa.field("stratum_key", pa.string(), nullable=False),
        pa.field("is_steady_prefix", pa.bool_(), nullable=False),
        pa.field("is_ood", pa.bool_(), nullable=False),
        pa.field("ood_pack_name", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("thermal_mode", pa.string(), nullable=False),
        pa.field("capacitance_policy", pa.string(), nullable=False),
        pa.field("file_relpath", pa.string(), nullable=False),
        pa.field("row_group_idx", pa.int32(), nullable=False),
        pa.field("n_steps", pa.int32(), nullable=False),
        pa.field("m_steady_ref_kg", pa.float64(), nullable=False),
        pa.field("runtime_s", pa.float64(), nullable=False),
        pa.field("eps_baro", pa.float64(), nullable=False),
        pa.field("eps_breath", pa.float64(), nullable=False),
        pa.field("max_abs_dm_post_prefix_kg_s", pa.float64(), nullable=False),
        pa.field("min_p_bar", pa.float64(), nullable=False),
        pa.field("max_p_bar", pa.float64(), nullable=False),
        pa.field("min_f_kg_s", pa.float64(), nullable=False),
        pa.field("max_f_kg_s", pa.float64(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("scenario_meta_json", pa.string(), nullable=False),
    ],
    metadata={b"sml.schema_id": b"sml-pool-manifest-v4"},
)

MANIFEST_FLOAT64_COLS: List[str] = [
    f.name for f in MANIFEST_SCHEMA_V4 if pa.types.is_float64(f.type)
]


REJECTION_LEDGER_SCHEMA_V4: pa.Schema = pa.schema(
    [
        pa.field("scenario_id", pa.string(), nullable=False),
        pa.field("campaign_id", pa.string(), nullable=False),
        pa.field("sobol_idx", pa.int32(), nullable=False),
        pa.field("seed_hex", pa.string(), nullable=False),
        pa.field("alpha_eps", pa.float64(), nullable=False),
        pa.field("k_c", pa.float64(), nullable=False),
        pa.field("lhs_eps_drift_prior_kg_s", pa.float64(), nullable=False),
        pa.field("p_anchor_bar", pa.float64(), nullable=False),
        pa.field("m_ss_kg_s", pa.float64(), nullable=False),
        pa.field("dT_season_K", pa.float64(), nullable=False),
        pa.field("alpha_T_diurnal", pa.float64(), nullable=False),
        pa.field("event_family", pa.string(), nullable=False),
        pa.field("history_pattern", pa.string(), nullable=False),
        pa.field("thermal_regime", pa.string(), nullable=False),
        pa.field("stratum_key", pa.string(), nullable=False),
        pa.field("is_steady_prefix", pa.bool_(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("reason_code", pa.string(), nullable=False),
        pa.field("reason_detail", pa.string(), nullable=False),
        pa.field("t_fail_s", pa.float64(), nullable=True),
        pa.field("runtime_s", pa.float64(), nullable=False),
    ],
    metadata={b"sml.schema_id": b"sml-pool-rejection-ledger-v4"},
)

REJECTION_FLOAT64_COLS: List[str] = [
    f.name for f in REJECTION_LEDGER_SCHEMA_V4 if pa.types.is_float64(f.type)
]


FAILED_TRACES_SCHEMA_V4: pa.Schema = pa.schema(
    [
        pa.field("scenario_id", pa.string(), nullable=False),
        pa.field("campaign_id", pa.string(), nullable=False),
        pa.field("reason_code", pa.string(), nullable=False),
        pa.field("step_idx", pa.int16(), nullable=False),
        pa.field("t_s", pa.float64(), nullable=False),
        pa.field("P_in_bar", pa.float64(), nullable=True),
        pa.field("P_out_bar", pa.float64(), nullable=True),
        pa.field("m_in_inst_kg_s", pa.float64(), nullable=True),
        pa.field("m_out_inst_kg_s", pa.float64(), nullable=True),
    ],
    metadata={b"sml.schema_id": b"sml-pool-failed-traces-v4"},
)

FAILED_TRACES_FLOAT64_COLS: List[str] = [
    f.name for f in FAILED_TRACES_SCHEMA_V4 if pa.types.is_float64(f.type)
]


# ---------------------------------------------------------------------------
# Internal Field Access & Validation Helpers
# ---------------------------------------------------------------------------


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_2d_spatial(arr: Any, n_steps: int, expected_width: int, col_name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{col_name} must be 2D, got shape {a.shape}")
    if a.shape == (n_steps, expected_width):
        return np.ascontiguousarray(a, dtype=np.float64)
    if a.shape == (expected_width, n_steps) and n_steps != expected_width:
        return np.ascontiguousarray(a.T, dtype=np.float64)
    raise ValueError(
        f"{col_name} shape {a.shape} does not match expected ({n_steps}, {expected_width})"
    )


def _fixed_size_list_array(mat_2d: np.ndarray) -> pa.FixedSizeListArray:
    mat = np.ascontiguousarray(mat_2d, dtype=np.float64)
    n_rows, width = mat.shape
    flat = pa.array(mat.reshape(n_rows * width), type=pa.float64())
    return pa.FixedSizeListArray.from_arrays(flat, width)


def _extract_1d_float64(obj: Any, name: str, n_steps: int) -> np.ndarray:
    val = _get_field(obj, name)
    if val is None:
        raise KeyError(f"Trajectory record missing required column {name!r}")
    if np.ndim(val) == 0:
        return np.full(n_steps, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.shape != (n_steps,):
        raise ValueError(f"Column {name!r} has shape {arr.shape}, expected ({n_steps},)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _write_parquet_strict(
    table: pa.Table,
    output_path: Path,
    *,
    row_group_size: Optional[int] = None,
    use_dictionary: Union[bool, List[str]] = False,
    use_byte_stream_split: Union[bool, List[str]] = False,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, Any] = {
        "compression": "zstd",
        "compression_level": 5,
        "use_dictionary": use_dictionary,
        "use_byte_stream_split": use_byte_stream_split,
    }
    if row_group_size is not None:
        kwargs["row_group_size"] = int(row_group_size)
    pq.write_table(table, output_path, **kwargs)


# ---------------------------------------------------------------------------
# Trajectory Arrow Table Construction & Unnesting (§6.2)
# ---------------------------------------------------------------------------


def build_trajectory_table(
    records: Sequence[Tuple[Any, Any]],
    *,
    n_nodes: int = DEFAULT_N_NODES,
    cadence_s: int = DEFAULT_CADENCE_S,
    quadrature: str = "gauss_legendre_16pt",
    cap_policy: str = "inlet",
    engine_git_sha: str = "unknown",
    pvt_sha256: str = "unknown",
) -> pa.Table:
    """
    Assemble one or more `(spec, traj_record)` pairs into a single schema-enforced
    `pa.Table` conforming to `sml-pool-traj-v4`, sorted strictly by
    `(scenario_id, step_idx)`.
    """
    schema = build_trajectory_schema(
        n_nodes=n_nodes,
        cadence_s=cadence_s,
        quadrature=quadrature,
        cap_policy=cap_policy,
        engine_git_sha=engine_git_sha,
        pvt_sha256=pvt_sha256,
    )
    if not records:
        return schema.empty_table()

    # Sort scenarios by scenario_id so the concatenated table is sorted by (scenario_id, step_idx)
    sorted_pairs = sorted(
        records,
        key=lambda pair: str(
            _get_field(pair[0], "scenario_id")
            or _get_field(pair[1], "scenario_id", "")
        ),
    )

    n_seg = int(n_nodes) - 1
    sid_chunks: List[List[str]] = []
    cid_chunks: List[List[str]] = []
    step_chunks: List[np.ndarray] = []
    ts_chunks: List[np.ndarray] = []
    steady_chunks: List[np.ndarray] = []
    rec95_chunks: List[np.ndarray] = []
    scalar_chunks: Dict[str, List[np.ndarray]] = {
        col: [] for col in TRAJECTORY_FLOAT64_SCALAR_COLS
    }
    p_node_chunks: List[np.ndarray] = []
    f_seg_chunks: List[np.ndarray] = []
    t_node_chunks: List[np.ndarray] = []

    for spec, rec in sorted_pairs:
        sid = str(_get_field(spec, "scenario_id") or _get_field(rec, "scenario_id"))
        cid = str(_get_field(spec, "campaign_id") or _get_field(rec, "campaign_id", ""))

        raw_p_in = _get_field(rec, "P_in_bar")
        if raw_p_in is None:
            raise KeyError(f"Trajectory {sid} missing 'P_in_bar'")
        n_steps = int(len(raw_p_in))

        raw_step = _get_field(rec, "step_idx")
        if raw_step is None:
            step_idx = np.arange(n_steps, dtype=np.int16)
        else:
            step_idx = np.asarray(raw_step, dtype=np.int16).ravel()

        raw_ts = _get_field(rec, "t_s")
        if raw_ts is None:
            t_s = (step_idx.astype(np.int32)) * np.int32(cadence_s)
        else:
            t_s = np.asarray(raw_ts, dtype=np.int32).ravel()

        # Sort within scenario by step_idx if not already strictly increasing
        order = np.argsort(step_idx, kind="mergesort")
        step_idx = step_idx[order]
        t_s = t_s[order]

        raw_steady = _get_field(rec, "is_steady_prefix")
        if raw_steady is None:
            has_prefix = bool(_get_field(spec, "is_steady_prefix", False))
            prefix_s = int(round(float(_get_field(spec, "steady_prefix_h", 48.0)) * 3600.0))
            is_steady_arr = (t_s <= prefix_s) if has_prefix else np.zeros(n_steps, dtype=bool)
        elif np.ndim(raw_steady) == 0:
            is_steady_arr = np.full(n_steps, bool(raw_steady), dtype=bool)
        else:
            is_steady_arr = np.asarray(raw_steady, dtype=bool).ravel()[order]

        # Extract scalar float64 columns
        sc_vals: Dict[str, np.ndarray] = {}
        for col in TRAJECTORY_FLOAT64_SCALAR_COLS:
            if col == "m_steady_ref_kg" and _get_field(rec, col) is None:
                fallback_m = _get_field(rec, "m_steady_ref_scalar_kg")
                if fallback_m is None:
                    fallback_m = float(_get_field(rec, "linepack_eos_kg")[0])
                arr = np.full(n_steps, float(fallback_m), dtype=np.float64)
            else:
                arr = _extract_1d_float64(rec, col, n_steps)[order]
            sc_vals[col] = arr

        raw_rec95 = _get_field(rec, "recovery_95_flag")
        if raw_rec95 is None:
            rec95_arr = sc_vals["linepack_eos_kg"] >= (0.95 * sc_vals["m_steady_ref_kg"])
        else:
            rec95_arr = np.asarray(raw_rec95, dtype=bool).ravel()[order]

        p_node = _as_2d_spatial(_get_field(rec, "P_node_bar"), n_steps, n_nodes, "P_node_bar")[order]
        f_seg = _as_2d_spatial(_get_field(rec, "F_seg_kg_s"), n_steps, n_seg, "F_seg_kg_s")[order]
        t_node = _as_2d_spatial(_get_field(rec, "T_node_K"), n_steps, n_nodes, "T_node_K")[order]

        # Contract verification (§6.2): P_node_bar[0] == P_in_bar and P_node_bar[39] == P_out_bar
        if not np.allclose(p_node[:, 0], sc_vals["P_in_bar"], rtol=0.0, atol=1e-9):
            raise ValueError(f"Trajectory {sid}: P_node_bar[:, 0] != P_in_bar")
        if not np.allclose(p_node[:, -1], sc_vals["P_out_bar"], rtol=0.0, atol=1e-9):
            raise ValueError(f"Trajectory {sid}: P_node_bar[:, -1] != P_out_bar")

        sid_chunks.append([sid] * n_steps)
        cid_chunks.append([cid] * n_steps)
        step_chunks.append(step_idx)
        ts_chunks.append(t_s)
        steady_chunks.append(is_steady_arr)
        rec95_chunks.append(rec95_arr)
        for col in TRAJECTORY_FLOAT64_SCALAR_COLS:
            scalar_chunks[col].append(sc_vals[col])
        p_node_chunks.append(p_node)
        f_seg_chunks.append(f_seg)
        t_node_chunks.append(t_node)

    all_sids = [s for chunk in sid_chunks for s in chunk]
    all_cids = [c for chunk in cid_chunks for c in chunk]

    col_arrays: Dict[str, pa.Array] = {
        "scenario_id": pa.array(all_sids, type=pa.string()).dictionary_encode().cast(
            pa.dictionary(pa.int16(), pa.string())
        ),
        "campaign_id": pa.array(all_cids, type=pa.string()).dictionary_encode().cast(
            pa.dictionary(pa.int8(), pa.string())
        ),
        "step_idx": pa.array(np.concatenate(step_chunks), type=pa.int16()),
        "t_s": pa.array(np.concatenate(ts_chunks), type=pa.int32()),
        "is_steady_prefix": pa.array(np.concatenate(steady_chunks), type=pa.bool_()),
        "recovery_95_flag": pa.array(np.concatenate(rec95_chunks), type=pa.bool_()),
        "P_node_bar": _fixed_size_list_array(np.vstack(p_node_chunks)),
        "F_seg_kg_s": _fixed_size_list_array(np.vstack(f_seg_chunks)),
        "T_node_K": _fixed_size_list_array(np.vstack(t_node_chunks)),
    }
    for col in TRAJECTORY_FLOAT64_SCALAR_COLS:
        col_arrays[col] = pa.array(np.concatenate(scalar_chunks[col]), type=pa.float64())

    arrays = [col_arrays[field.name] for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def trajectory_table_to_dict(table: pa.Table) -> Dict[str, Any]:
    """
    Convert a single-scenario (or multi-row) `sml-pool-traj-v4` Arrow Table into
    a dictionary of contiguous NumPy arrays, zero-copy unpacking `FixedSizeList`
    columns to 2D `(T, 40)` / `(T, 39)` float64 arrays.
    """
    n_rows = table.num_rows
    out: Dict[str, Any] = {}
    for field in table.schema:
        name = field.name
        col = table.column(name)
        if pa.types.is_fixed_size_list(field.type):
            width = field.type.list_size
            combined = col.combine_chunks()
            if n_rows == 0:
                out[name] = np.empty((0, width), dtype=np.float64)
            else:
                vals = combined.values.to_numpy(zero_copy_only=False)
                out[name] = np.ascontiguousarray(vals, dtype=np.float64).reshape(n_rows, width)
        elif pa.types.is_dictionary(field.type):
            out[name] = col.to_pylist()
        elif pa.types.is_boolean(field.type):
            out[name] = np.asarray(col.to_numpy(zero_copy_only=False), dtype=bool)
        else:
            out[name] = np.asarray(col.to_numpy(zero_copy_only=False))
    return out


def unnest_trajectory_table(table: pa.Table) -> pd.DataFrame:
    """
    Unnest a `sml-pool-traj-v4` PyArrow table into a flat pandas DataFrame with
    strict `%02d` zero-padded spatial column names (SPEC-DG-V4.1 §6.2 & FIX-06):
      - `P_node_00` .. `P_node_39`
      - `F_seg_00`  .. `F_seg_38`
      - `T_node_00` .. `T_node_39`
    """
    data = trajectory_table_to_dict(table)
    flat_cols: Dict[str, Any] = {}

    for field in table.schema:
        name = field.name
        if name == "P_node_bar":
            mat = data[name]
            for i in range(mat.shape[1]):
                flat_cols[f"P_node_{i:02d}"] = mat[:, i]
        elif name == "F_seg_kg_s":
            mat = data[name]
            for i in range(mat.shape[1]):
                flat_cols[f"F_seg_{i:02d}"] = mat[:, i]
        elif name == "T_node_K":
            mat = data[name]
            for i in range(mat.shape[1]):
                flat_cols[f"T_node_{i:02d}"] = mat[:, i]
        else:
            flat_cols[name] = data[name]

    return pd.DataFrame(flat_cols)


# ---------------------------------------------------------------------------
# Manifest, Rejection Ledger & Campaign / OOD Pack Writers (§6.1)
# ---------------------------------------------------------------------------


def _build_manifest_row(
    spec: Any,
    rec: Any,
    *,
    file_relpath: str,
    row_group_idx: int,
) -> Dict[str, Any]:
    p_node = np.asarray(_get_field(rec, "P_node_bar"), dtype=np.float64)
    f_seg = np.asarray(_get_field(rec, "F_seg_kg_s"), dtype=np.float64)
    m_in = np.asarray(_get_field(rec, "m_in_inst_kg_s"), dtype=np.float64)
    m_out = np.asarray(_get_field(rec, "m_out_inst_kg_s"), dtype=np.float64)
    t_s = np.asarray(_get_field(rec, "t_s"), dtype=np.int32)
    lp_eos = np.asarray(_get_field(rec, "linepack_eos_kg"), dtype=np.float64)
    lp_baro = np.asarray(_get_field(rec, "linepack_baro_kg"), dtype=np.float64)
    lp_flow = np.asarray(_get_field(rec, "linepack_flow_kg"), dtype=np.float64)

    m_steady_ref = _get_field(rec, "m_steady_ref_scalar_kg")
    if m_steady_ref is None:
        raw_ref = _get_field(rec, "m_steady_ref_kg")
        m_steady_ref = (
            float(raw_ref[0])
            if raw_ref is not None and np.ndim(raw_ref) > 0
            else float(raw_ref)
            if raw_ref is not None
            else float(lp_eos[0])
        )

    eps_baro = _get_field(rec, "eps_baro")
    if eps_baro is None:
        eps_baro = float(np.max(np.abs(lp_baro - lp_flow)) / max(m_steady_ref, 1.0))

    eps_breath = _get_field(rec, "eps_breath")
    if eps_breath is None:
        eps_breath = float(np.max(np.abs(lp_eos - lp_flow)) / max(m_steady_ref, 1.0))

    max_abs_dm = _get_field(rec, "max_abs_dm_post_prefix_kg_s")
    if max_abs_dm is None:
        m_ss = float(_get_field(spec, "m_ss_kg_s", float(m_in[0])))
        prefix_s = int(round(float(_get_field(spec, "steady_prefix_h", 48.0)) * 3600.0))
        post = t_s > prefix_s
        if np.any(post):
            max_abs_dm = float(
                max(
                    np.max(np.abs(m_in[post] - m_ss)),
                    np.max(np.abs(m_out[post] - m_ss)),
                )
            )
        else:
            max_abs_dm = 0.0

    extra_meta = {
        "event_params": _get_field(spec, "event_params", {}) or {},
    }
    if hasattr(spec, "to_metadata_dict"):
        extra_meta["spec"] = spec.to_metadata_dict()

    return {
        "scenario_id": str(_get_field(spec, "scenario_id")),
        "campaign_id": str(_get_field(spec, "campaign_id", "")),
        "sobol_idx": int(_get_field(spec, "sobol_idx", 0)),
        "seed_hex": str(_get_field(spec, "seed_hex", "")),
        "alpha_eps": float(_get_field(spec, "alpha_eps", 1.0)),
        "k_c": float(_get_field(spec, "k_c", 1.0)),
        "lhs_eps_drift_prior_kg_s": float(_get_field(spec, "lhs_eps_drift_prior_kg_s", 0.0)),
        "p_anchor_bar": float(_get_field(spec, "p_anchor_bar", float(p_node[0, 0]))),
        "m_ss_kg_s": float(_get_field(spec, "m_ss_kg_s", float(m_in[0]))),
        "m_max_feasible_kg_s": float(_get_field(spec, "m_max_feasible_kg_s", 135.0)),
        "p_out_steady_bar": float(_get_field(spec, "p_out_steady_bar", float(p_node[0, -1]))),
        "dT_season_K": float(_get_field(spec, "dT_season_K", 0.0)),
        "alpha_T_diurnal": float(_get_field(spec, "alpha_T_diurnal", 1.0)),
        "T_in_base_K": float(_get_field(spec, "T_in_base_K", 319.15)),
        "T_out_base_K": float(_get_field(spec, "T_out_base_K", 291.01)),
        "event_family": str(_get_field(spec, "event_family", "unknown")),
        "history_pattern": str(_get_field(spec, "history_pattern", "unknown")),
        "thermal_regime": str(_get_field(spec, "thermal_regime", "nominal")),
        "stratum_key": str(_get_field(spec, "stratum_key", "")),
        "is_steady_prefix": bool(_get_field(spec, "is_steady_prefix", False)),
        "is_ood": bool(_get_field(spec, "is_ood", False)),
        "ood_pack_name": str(_get_field(spec, "ood_pack_name", "")),
        "split": str(_get_field(spec, "split", "train")),
        "thermal_mode": str(_get_field(spec, "thermal_mode", "pchip_instant")),
        "capacitance_policy": str(_get_field(spec, "capacitance_policy", "inlet")),
        "file_relpath": str(file_relpath),
        "row_group_idx": int(row_group_idx),
        "n_steps": int(len(t_s)),
        "m_steady_ref_kg": float(m_steady_ref),
        "runtime_s": float(_get_field(rec, "runtime_s", 0.0) or 0.0),
        "eps_baro": float(eps_baro),
        "eps_breath": float(eps_breath),
        "max_abs_dm_post_prefix_kg_s": float(max_abs_dm),
        "min_p_bar": float(np.min(p_node)),
        "max_p_bar": float(np.max(p_node)),
        "min_f_kg_s": float(min(np.min(f_seg), np.min(m_in), np.min(m_out))),
        "max_f_kg_s": float(max(np.max(f_seg), np.max(m_in), np.max(m_out))),
        "status": "ACCEPTED",
        "scenario_meta_json": json.dumps(extra_meta, sort_keys=True, default=str),
    }


def _build_rejection_row(spec: Any, rec: Any) -> Dict[str, Any]:
    t_fail = _get_field(rec, "t_fail_s")
    return {
        "scenario_id": str(_get_field(spec, "scenario_id")),
        "campaign_id": str(_get_field(spec, "campaign_id", "")),
        "sobol_idx": int(_get_field(spec, "sobol_idx", 0)),
        "seed_hex": str(_get_field(spec, "seed_hex", "")),
        "alpha_eps": float(_get_field(spec, "alpha_eps", 1.0)),
        "k_c": float(_get_field(spec, "k_c", 1.0)),
        "lhs_eps_drift_prior_kg_s": float(_get_field(spec, "lhs_eps_drift_prior_kg_s", 0.0)),
        "p_anchor_bar": float(_get_field(spec, "p_anchor_bar", 60.0)),
        "m_ss_kg_s": float(_get_field(spec, "m_ss_kg_s", 100.0)),
        "dT_season_K": float(_get_field(spec, "dT_season_K", 0.0)),
        "alpha_T_diurnal": float(_get_field(spec, "alpha_T_diurnal", 1.0)),
        "event_family": str(_get_field(spec, "event_family", "unknown")),
        "history_pattern": str(_get_field(spec, "history_pattern", "unknown")),
        "thermal_regime": str(_get_field(spec, "thermal_regime", "nominal")),
        "stratum_key": str(_get_field(spec, "stratum_key", "")),
        "is_steady_prefix": bool(_get_field(spec, "is_steady_prefix", False)),
        "split": str(_get_field(spec, "split", "train")),
        "reason_code": str(_get_field(rec, "reason_code", "UNKNOWN_FAILURE") or "UNKNOWN_FAILURE"),
        "reason_detail": str(_get_field(rec, "reason_detail", "") or ""),
        "t_fail_s": float(t_fail) if t_fail is not None and np.isfinite(t_fail) else None,
        "runtime_s": float(_get_field(rec, "runtime_s", 0.0) or 0.0),
    }


def _extract_failed_trace_rows(spec: Any, rec: Any) -> List[Dict[str, Any]]:
    sid = str(_get_field(spec, "scenario_id"))
    cid = str(_get_field(spec, "campaign_id", ""))
    reason = str(_get_field(rec, "reason_code", "UNKNOWN_FAILURE") or "UNKNOWN_FAILURE")
    trace_src = _get_field(rec, "failed_trace")
    if not isinstance(trace_src, Mapping):
        trace_src = rec
    raw_ts = _get_field(trace_src, "t_s")
    if raw_ts is None or len(raw_ts) == 0:
        return []
    t_arr = np.asarray(raw_ts, dtype=np.float64).ravel()
    n = len(t_arr)
    p_in = _get_field(trace_src, "P_in_bar")
    p_out = _get_field(trace_src, "P_out_bar")
    m_in = _get_field(trace_src, "m_in_inst_kg_s")
    if m_in is None:
        m_in = _get_field(rec, "m_in_inst_kg_s")
    m_out = _get_field(trace_src, "m_out_inst_kg_s")
    if m_out is None:
        m_out = _get_field(rec, "m_out_inst_kg_s")
    rows: List[Dict[str, Any]] = []
    for k in range(n):
        rows.append(
            {
                "scenario_id": sid,
                "campaign_id": cid,
                "reason_code": reason,
                "step_idx": int(k),
                "t_s": float(t_arr[k]),
                "P_in_bar": float(p_in[k]) if p_in is not None and k < len(p_in) else None,
                "P_out_bar": float(p_out[k]) if p_out is not None and k < len(p_out) else None,
                "m_in_inst_kg_s": float(m_in[k]) if m_in is not None and k < len(m_in) else None,
                "m_out_inst_kg_s": float(m_out[k]) if m_out is not None and k < len(m_out) else None,
            }
        )
    return rows


def _rows_to_table(rows: List[Dict[str, Any]], schema: pa.Schema) -> pa.Table:
    if not rows:
        return schema.empty_table()
    col_data = {f.name: [r.get(f.name) for r in rows] for f in schema}
    arrays = [pa.array(col_data[f.name], type=f.type) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def _write_pool_unit(
    unit_dir: Path,
    specs: Sequence[Any],
    results: Sequence[Any],
    *,
    hive_partition_by_split: bool,
    engine_git_sha: str = "unknown",
    pvt_sha256: str = "unknown",
    config_resolved: Optional[Mapping[str, Any]] = None,
    shard_scenarios_per_file: int = DEFAULT_SHARD_SCENARIOS_PER_FILE,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    cadence_s: int = DEFAULT_CADENCE_S,
    quadrature: str = "gauss_legendre_16pt",
    cap_policy: str = "inlet",
    n_nodes: int = DEFAULT_N_NODES,
) -> Dict[str, Any]:
    """
    Shared writer for both main campaigns (`campaigns/<campaign_id>/`) and
    physically isolated OOD packs (`ood_packs/<pack_name>/`).
    """
    if len(specs) != len(results):
        raise ValueError(f"specs ({len(specs)}) and results ({len(results)}) length mismatch")

    unit_dir = Path(unit_dir)
    traj_root = unit_dir / "trajectories"
    rej_dir = unit_dir / "rejected"
    traj_root.mkdir(parents=True, exist_ok=True)
    rej_dir.mkdir(parents=True, exist_ok=True)

    if config_resolved is not None:
        with open(unit_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(dict(config_resolved), f, sort_keys=False)

    accepted_by_bucket: Dict[str, List[Tuple[Any, Any]]] = {}
    rejection_rows: List[Dict[str, Any]] = []
    failed_trace_rows: List[Dict[str, Any]] = []

    for spec, rec in zip(specs, results):
        is_accepted = bool(_get_field(rec, "accepted", True))
        if is_accepted:
            bucket = str(_get_field(spec, "split", "train")) if hive_partition_by_split else "__all__"
            accepted_by_bucket.setdefault(bucket, []).append((spec, rec))
        else:
            rejection_rows.append(_build_rejection_row(spec, rec))
            failed_trace_rows.extend(_extract_failed_trace_rows(spec, rec))

    manifest_rows: List[Dict[str, Any]] = []
    written_files: List[str] = []

    for bucket in sorted(accepted_by_bucket.keys()):
        pairs = sorted(
            accepted_by_bucket[bucket],
            key=lambda p: str(_get_field(p[0], "scenario_id")),
        )
        part_dir = (traj_root / f"split={bucket}") if hive_partition_by_split else traj_root
        part_dir.mkdir(parents=True, exist_ok=True)

        chunk_size = max(1, int(shard_scenarios_per_file))
        for part_idx, start in enumerate(range(0, len(pairs), chunk_size)):
            chunk = pairs[start : start + chunk_size]
            part_path = part_dir / f"part-{part_idx:04d}.parquet"
            rel_path = part_path.relative_to(unit_dir).as_posix()

            table = build_trajectory_table(
                chunk,
                n_nodes=n_nodes,
                cadence_s=cadence_s,
                quadrature=quadrature,
                cap_policy=cap_policy,
                engine_git_sha=engine_git_sha,
                pvt_sha256=pvt_sha256,
            )
            _write_parquet_strict(
                table,
                part_path,
                row_group_size=row_group_size,
                use_dictionary=TRAJECTORY_DICT_COLUMNS,
                use_byte_stream_split=TRAJECTORY_BSS_COLUMNS,
            )
            written_files.append(rel_path)

            for rg_idx, (spec, rec) in enumerate(chunk):
                manifest_rows.append(
                    _build_manifest_row(
                        spec,
                        rec,
                        file_relpath=rel_path,
                        row_group_idx=rg_idx,
                    )
                )

    manifest_rows.sort(key=lambda r: (r["split"], r["scenario_id"]))
    manifest_table = _rows_to_table(manifest_rows, MANIFEST_SCHEMA_V4)
    _write_parquet_strict(
        manifest_table,
        unit_dir / "manifest.parquet",
        use_dictionary=False,
        use_byte_stream_split=MANIFEST_FLOAT64_COLS,
    )

    rejection_table = _rows_to_table(rejection_rows, REJECTION_LEDGER_SCHEMA_V4)
    _write_parquet_strict(
        rejection_table,
        rej_dir / "rejection_ledger.parquet",
        use_dictionary=False,
        use_byte_stream_split=REJECTION_FLOAT64_COLS,
    )

    failed_traces_table = _rows_to_table(failed_trace_rows, FAILED_TRACES_SCHEMA_V4)
    _write_parquet_strict(
        failed_traces_table,
        rej_dir / "failed_traces.parquet",
        use_dictionary=False,
        use_byte_stream_split=FAILED_TRACES_FLOAT64_COLS,
    )

    n_total = len(specs)
    n_accepted = len(manifest_rows)
    n_rejected = len(rejection_rows)

    return {
        "unit_dir": str(unit_dir),
        "n_candidates": n_total,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "acceptance_rate": float(n_accepted / n_total) if n_total > 0 else 0.0,
        "written_files": written_files,
        "manifest_path": str(unit_dir / "manifest.parquet"),
        "rejection_ledger_path": str(rej_dir / "rejection_ledger.parquet"),
        "failed_traces_path": str(rej_dir / "failed_traces.parquet"),
    }


def write_campaign_pool(
    pool_dir: Union[str, Path],
    campaign_id: str,
    specs: Sequence[Any],
    results: Sequence[Any],
    *,
    engine_git_sha: str = "unknown",
    pvt_sha256: str = "unknown",
    config_resolved: Optional[Mapping[str, Any]] = None,
    shard_scenarios_per_file: int = DEFAULT_SHARD_SCENARIOS_PER_FILE,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    cadence_s: int = DEFAULT_CADENCE_S,
    quadrature: str = "gauss_legendre_16pt",
    cap_policy: str = "inlet",
    n_nodes: int = DEFAULT_N_NODES,
) -> Dict[str, Any]:
    """
    Write a Phase-1 main campaign under `<pool_dir>/campaigns/<campaign_id>/`
    with Hive-partitioned `trajectories/split={train,val,test}/part-XXXX.parquet`.
    """
    campaign_dir = Path(pool_dir) / "campaigns" / str(campaign_id)
    summary = _write_pool_unit(
        campaign_dir,
        specs,
        results,
        hive_partition_by_split=True,
        engine_git_sha=engine_git_sha,
        pvt_sha256=pvt_sha256,
        config_resolved=config_resolved,
        shard_scenarios_per_file=shard_scenarios_per_file,
        row_group_size=row_group_size,
        cadence_s=cadence_s,
        quadrature=quadrature,
        cap_policy=cap_policy,
        n_nodes=n_nodes,
    )
    summary["campaign_id"] = str(campaign_id)
    return summary


def write_ood_pack(
    pool_dir: Union[str, Path],
    pack_name: str,
    specs: Sequence[Any],
    results: Sequence[Any],
    *,
    engine_git_sha: str = "unknown",
    pvt_sha256: str = "unknown",
    config_resolved: Optional[Mapping[str, Any]] = None,
    shard_scenarios_per_file: int = DEFAULT_SHARD_SCENARIOS_PER_FILE,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    cadence_s: int = DEFAULT_CADENCE_S,
    quadrature: str = "gauss_legendre_16pt",
    cap_policy: str = "inlet",
    n_nodes: int = DEFAULT_N_NODES,
) -> Dict[str, Any]:
    """
    Write a frozen OOD pack under `<pool_dir>/ood_packs/<pack_name>/`,
    physically isolated outside `campaigns/`.
    """
    ood_dir = Path(pool_dir) / "ood_packs" / str(pack_name)
    summary = _write_pool_unit(
        ood_dir,
        specs,
        results,
        hive_partition_by_split=False,
        engine_git_sha=engine_git_sha,
        pvt_sha256=pvt_sha256,
        config_resolved=config_resolved,
        shard_scenarios_per_file=shard_scenarios_per_file,
        row_group_size=row_group_size,
        cadence_s=cadence_s,
        quadrature=quadrature,
        cap_policy=cap_policy,
        n_nodes=n_nodes,
    )
    summary["pack_name"] = str(pack_name)
    return summary


# ---------------------------------------------------------------------------
# Append-Only Pool Registry & Sobol Cursor Tracking (§6.1)
# ---------------------------------------------------------------------------


def load_pool_registry(pool_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load `pool_registry.json`, returning an initialized skeleton if absent."""
    reg_path = Path(pool_dir) / "pool_registry.json"
    if not reg_path.exists():
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "sobol_cursors": {"default": 0},
            "assets_lock": {},
            "campaigns": [],
            "ood_packs": {},
        }
    with open(reg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("schema_version", REGISTRY_SCHEMA_VERSION)
    data.setdefault("sobol_cursors", {"default": 0})
    data.setdefault("assets_lock", {})
    data.setdefault("campaigns", [])
    data.setdefault("ood_packs", {})
    return data


def get_sobol_cursor(
    pool_dir: Union[str, Path], sampler_key: str = "default"
) -> int:
    """Return the current monotonic Sobol sequence cursor for `sampler_key`."""
    reg = load_pool_registry(pool_dir)
    return int(reg.get("sobol_cursors", {}).get(str(sampler_key), 0))


def update_pool_registry(
    pool_dir: Union[str, Path],
    *,
    campaign_entry: Optional[Mapping[str, Any]] = None,
    ood_entry: Optional[Mapping[str, Any]] = None,
    asset_entries: Optional[Mapping[str, Any]] = None,
    sobol_cursor: Optional[int] = None,
    sampler_key: str = "default",
) -> Dict[str, Any]:
    """
    Update `pool_registry.json` with monotonic Sobol cursor tracking, asset lock
    digests, and append-only campaign / OOD catalog records.
    """
    pool_path = Path(pool_dir)
    pool_path.mkdir(parents=True, exist_ok=True)
    reg = load_pool_registry(pool_path)

    now_iso = datetime.now(timezone.utc).isoformat()
    reg["updated_utc"] = now_iso

    if asset_entries:
        reg["assets_lock"].update(dict(asset_entries))

    if sobol_cursor is not None:
        prev = int(reg["sobol_cursors"].get(str(sampler_key), 0))
        new_cursor = int(sobol_cursor)
        if new_cursor < prev:
            raise ValueError(
                f"Sobol cursor must be monotonically non-decreasing: "
                f"attempted {new_cursor} < existing {prev} for key {sampler_key!r}"
            )
        reg["sobol_cursors"][str(sampler_key)] = new_cursor

    if campaign_entry is not None:
        entry = dict(campaign_entry)
        entry.setdefault("registered_utc", now_iso)
        cid = entry.get("campaign_id")
        existing_ids = {c.get("campaign_id") for c in reg["campaigns"]}
        if cid in existing_ids:
            reg["campaigns"] = [
                entry if c.get("campaign_id") == cid else c for c in reg["campaigns"]
            ]
        else:
            reg["campaigns"].append(entry)

    if ood_entry is not None:
        entry = dict(ood_entry)
        entry.setdefault("registered_utc", now_iso)
        pname = str(entry["pack_name"])
        reg["ood_packs"][pname] = entry

    reg_path = pool_path / "pool_registry.json"
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, sort_keys=False)
    return reg


# ---------------------------------------------------------------------------
# Declarative Views (`views/<view_id>.json`) & Fast View Reader (§6.1)
# ---------------------------------------------------------------------------


@dataclass
class ResolvedPoolView:
    """Resolved snapshot of a declarative `views/<view_id>.json` specification."""

    view_id: str
    pool_dir: Path
    view_path: Path
    campaigns: List[str]
    ood_packs: List[str]
    campaign_dirs: Dict[str, Path]
    ood_pack_dirs: Dict[str, Path]
    manifest_df: pd.DataFrame
    ood_manifests: Dict[str, pd.DataFrame]
    all_manifest_df: pd.DataFrame
    rejection_df: pd.DataFrame
    ood_rejection_dfs: Dict[str, pd.DataFrame]
    view_metadata: Dict[str, Any] = field(default_factory=dict)


def write_view(
    pool_dir: Union[str, Path],
    view_id: str,
    *,
    campaigns: Sequence[str],
    ood_packs: Optional[Sequence[str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a declarative snapshot file `<pool_dir>/views/<view_id>.json`."""
    views_dir = Path(pool_dir) / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    view_path = views_dir / f"{view_id}.json"
    payload = {
        "schema_version": VIEW_SCHEMA_VERSION,
        "view_id": str(view_id),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "campaigns": [str(c) for c in campaigns],
        "ood_packs": [str(p) for p in (ood_packs or [])],
        "metadata": dict(metadata or {}),
    }
    with open(view_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return view_path


def resolve_view(
    pool_dir: Union[str, Path],
    view_id: str,
) -> ResolvedPoolView:
    """
    Resolve a pinned declarative view (`views/<view_id>.json`) into campaign
    manifests, OOD pack manifests, rejection ledgers, and absolute Parquet paths.
    """
    pool_path = Path(pool_dir)
    view_path = pool_path / "views" / f"{view_id}.json"
    if not view_path.exists():
        raise FileNotFoundError(f"Physics Pool view not found: {view_path}")

    with open(view_path, "r", encoding="utf-8") as f:
        view_doc = json.load(f)

    campaigns = [str(c) for c in view_doc.get("campaigns", [])]
    ood_packs = [str(p) for p in view_doc.get("ood_packs", [])]

    campaign_dirs: Dict[str, Path] = {}
    main_manifest_dfs: List[pd.DataFrame] = []
    main_rej_dfs: List[pd.DataFrame] = []

    for cid in campaigns:
        cdir = pool_path / "campaigns" / cid
        if not cdir.is_dir():
            raise FileNotFoundError(f"Campaign directory referenced by view {view_id!r} missing: {cdir}")
        campaign_dirs[cid] = cdir
        mpath = cdir / "manifest.parquet"
        if not mpath.exists():
            raise FileNotFoundError(f"Campaign manifest missing: {mpath}")
        mdf = pq.read_table(mpath).to_pandas()
        mdf["abs_file_path"] = [str((cdir / rel).resolve()) for rel in mdf["file_relpath"]]
        main_manifest_dfs.append(mdf)

        rpath = cdir / "rejected" / "rejection_ledger.parquet"
        if rpath.exists():
            main_rej_dfs.append(pq.read_table(rpath).to_pandas())

    manifest_df = (
        pd.concat(main_manifest_dfs, ignore_index=True)
        if main_manifest_dfs
        else MANIFEST_SCHEMA_V4.empty_table().to_pandas().assign(abs_file_path=pd.Series(dtype=str))
    )
    rejection_df = (
        pd.concat(main_rej_dfs, ignore_index=True)
        if main_rej_dfs
        else REJECTION_LEDGER_SCHEMA_V4.empty_table().to_pandas()
    )

    ood_pack_dirs: Dict[str, Path] = {}
    ood_manifests: Dict[str, pd.DataFrame] = {}
    ood_rejection_dfs: Dict[str, pd.DataFrame] = {}

    for pname in ood_packs:
        odir = pool_path / "ood_packs" / pname
        if not odir.is_dir():
            raise FileNotFoundError(f"OOD pack directory referenced by view {view_id!r} missing: {odir}")
        ood_pack_dirs[pname] = odir
        mpath = odir / "manifest.parquet"
        if not mpath.exists():
            raise FileNotFoundError(f"OOD pack manifest missing: {mpath}")
        odf = pq.read_table(mpath).to_pandas()
        odf["abs_file_path"] = [str((odir / rel).resolve()) for rel in odf["file_relpath"]]
        ood_manifests[pname] = odf

        rpath = odir / "rejected" / "rejection_ledger.parquet"
        if rpath.exists():
            ood_rejection_dfs[pname] = pq.read_table(rpath).to_pandas()

    all_parts = [manifest_df] + [ood_manifests[p] for p in ood_packs if p in ood_manifests]
    non_empty_parts = [df for df in all_parts if len(df) > 0]
    all_manifest_df = (
        pd.concat(non_empty_parts, ignore_index=True)
        if non_empty_parts
        else manifest_df.copy()
    )

    return ResolvedPoolView(
        view_id=str(view_id),
        pool_dir=pool_path,
        view_path=view_path,
        campaigns=campaigns,
        ood_packs=ood_packs,
        campaign_dirs=campaign_dirs,
        ood_pack_dirs=ood_pack_dirs,
        manifest_df=manifest_df,
        ood_manifests=ood_manifests,
        all_manifest_df=all_manifest_df,
        rejection_df=rejection_df,
        ood_rejection_dfs=ood_rejection_dfs,
        view_metadata=dict(view_doc.get("metadata", {})),
    )


def read_scenario_trajectory(
    parquet_path: Union[str, Path],
    *,
    row_group_idx: Optional[int] = None,
    scenario_id: Optional[str] = None,
    columns: Optional[Sequence[str]] = None,
) -> pa.Table:
    """
    Read a single scenario trajectory from a `sml-pool-traj-v4` Parquet file
    directly via `row_group_idx` (O(1) row-group seek) or by `scenario_id` filter.
    """
    pf = pq.ParquetFile(parquet_path)
    cols = list(columns) if columns is not None else None
    if row_group_idx is not None:
        return pf.read_row_group(int(row_group_idx), columns=cols)
    table = pf.read(columns=cols)
    if scenario_id is not None:
        import pyarrow.compute as pc

        sid_str = pc.cast(table.column("scenario_id"), pa.string())
        mask = pc.equal(sid_str, str(scenario_id))
        return table.filter(mask)
    return table


def iter_view_trajectories(
    pool_dir: Union[str, Path],
    view_id: str,
    *,
    splits: Optional[Sequence[str]] = None,
    include_ood: bool = True,
    columns: Optional[Sequence[str]] = None,
    as_dict: bool = True,
) -> Iterator[Tuple[Dict[str, Any], Union[Dict[str, Any], pa.Table]]]:
    """
    Stream `(manifest_row_dict, trajectory)` pairs from a resolved Physics Pool
    view by opening each Parquet part file once and iterating row groups directly
    (zero PDE re-runs, minimal I/O overhead).
    """
    view = resolve_view(pool_dir, view_id)
    df = view.all_manifest_df if include_ood else view.manifest_df
    if splits is not None:
        split_set = {str(s) for s in splits}
        df = df[df["split"].isin(split_set)]

    if df.empty:
        return

    cols = list(columns) if columns is not None else None
    # Group by file path so each ParquetFile handle is opened once
    for file_path, grp in df.groupby("abs_file_path", sort=False):
        pf = pq.ParquetFile(file_path)
        for row_dict in grp.sort_values("row_group_idx").to_dict(orient="records"):
            rg_idx = int(row_dict["row_group_idx"])
            table = pf.read_row_group(rg_idx, columns=cols)
            payload: Union[Dict[str, Any], pa.Table] = (
                trajectory_table_to_dict(table) if as_dict else table
            )
            yield row_dict, payload


# ---------------------------------------------------------------------------
# Campaign Read-Only Sealing (`chmod -R a-w`, §6.1)
# ---------------------------------------------------------------------------


def seal_campaign(campaign_dir: Union[str, Path]) -> None:
    """
    Seal a Phase-1 campaign (or OOD pack) directory read-only (`chmod -R a-w`)
    post-QA so immutable fluid-mechanics outputs cannot be accidentally mutated.
    """
    root = Path(campaign_dir)
    if not root.exists():
        raise FileNotFoundError(f"Cannot seal non-existent directory: {root}")

    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH

    # Bottom-up walk so children are sealed before their parent directories lose write bits
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        dp = Path(dirpath)
        for fname in filenames:
            fpath = dp / fname
            if not fpath.is_symlink():
                mode = fpath.stat().st_mode
                os.chmod(fpath, mode & ~write_mask)
        for dname in dirnames:
            sub = dp / dname
            if not sub.is_symlink():
                mode = sub.stat().st_mode
                os.chmod(sub, mode & ~write_mask)

    mode = root.stat().st_mode
    os.chmod(root, mode & ~write_mask)


def is_sealed(campaign_dir: Union[str, Path]) -> bool:
    """Return True iff the directory and all files/subdirs inside it have zero write bits."""
    root = Path(campaign_dir)
    if not root.exists():
        return False

    write_mask = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    if root.stat().st_mode & write_mask:
        return False

    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        for name in list(filenames) + list(dirnames):
            p = dp / name
            if not p.is_symlink() and (p.stat().st_mode & write_mask):
                return False
    return True

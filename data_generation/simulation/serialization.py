# ==============================================================================
# DATA SERIALIZATION & NORMALIZATION
# ------------------------------------------------------------------------------
# Handles saving simulation trajectories to disk using Apache Parquet strictly
# via PyArrow (>= 15.0) with BYTE_STREAM_SPLIT + Zstd compression and explicit
# Arrow schema enforcement (FIX-05). Preserves legacy 11-column / full-state
# layout for backward-compatible Phase-1 tests; v4.1 Physics Pool I/O lives in
# `data_generation/pool_io.py`.
# ==============================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from packaging.version import Version

from .runner import SimulationResult
from .scenario import Scenario

MIN_PYARROW_VERSION = Version("15.0.0")


def _ensure_pyarrow_version() -> None:
    if Version(pa.__version__) < MIN_PYARROW_VERSION:
        raise RuntimeError(
            f"pyarrow >= {MIN_PYARROW_VERSION} is required (found {pa.__version__})."
        )


def save_trajectory(
    result: SimulationResult, scenario: Scenario, output_path: Path
) -> None:
    """
    Save the continuous pipeline simulation trajectory to a Parquet file using
    PyArrow with explicit schema enforcement, BYTE_STREAM_SPLIT, and Zstd level 5.
    """
    _ensure_pyarrow_version()

    times = np.asarray(result.times, dtype=np.float64)

    # 1. Base Boundary Node Columns Dictionary (all float64)
    data_dict: Dict[str, np.ndarray] = {
        "time_s": times,
        "inlet_pressure_Pa": np.asarray(result.inlet_pressure, dtype=np.float64),
        "inlet_flow_kg_s": np.asarray(result.inlet_flow, dtype=np.float64),
        "inlet_temperature_K": np.asarray(result.inlet_temperature, dtype=np.float64),
        "outlet_pressure_Pa": np.asarray(result.outlet_pressure, dtype=np.float64),
        "outlet_flow_kg_s": np.asarray(result.outlet_flow, dtype=np.float64),
        "outlet_temperature_K": np.asarray(result.outlet_temperature, dtype=np.float64),
        "linepack_kg": np.asarray(result.linepack, dtype=np.float64),
        "roughness_multiplier": np.full_like(times, float(scenario.roughness_multiplier), dtype=np.float64),
        "kc_multiplier": np.full_like(times, float(scenario.kc_multiplier), dtype=np.float64),
        "inlet_drift_kg_s": np.full_like(times, float(scenario.inlet_drift_kg_s), dtype=np.float64),
    }

    # 2. Append internal spatial nodes if they were saved in the result
    if result.full_pressures is not None:
        full_p = np.asarray(result.full_pressures, dtype=np.float64)
        for i in range(full_p.shape[0]):
            data_dict[f"P_node_{i}"] = full_p[i, :]
    if result.full_mass_flows is not None:
        full_f = np.asarray(result.full_mass_flows, dtype=np.float64)
        for i in range(full_f.shape[0]):
            data_dict[f"F_seg_{i}"] = full_f[i, :]
    if result.full_temperatures is not None:
        full_t = np.asarray(result.full_temperatures, dtype=np.float64)
        for i in range(full_t.shape[0]):
            data_dict[f"T_node_{i}"] = full_t[i, :]

    # 3. Explicit Arrow schema & metadata header (strictly PyArrow, no fastparquet)
    custom_metadata = {
        b"scenario": json.dumps(scenario.to_dict()).encode("utf-8"),
        b"sml.parquet_backend": b"pyarrow",
    }
    schema = pa.schema(
        [pa.field(col, pa.float64(), nullable=False) for col in data_dict],
        metadata=custom_metadata,
    )
    arrays = [pa.array(arr, type=pa.float64()) for arr in data_dict.values()]
    table = pa.Table.from_arrays(arrays, schema=schema)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        output_path,
        compression="zstd",
        compression_level=5,
        use_byte_stream_split=True,
    )


def save_metadata(config_dict: Dict[str, Any], output_dir: Path) -> None:
    """Archive the generation configuration used to create this dataset."""
    meta_dir = Path(output_dir) / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    with open(meta_dir / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

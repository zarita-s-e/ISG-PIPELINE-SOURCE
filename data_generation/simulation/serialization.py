# ==============================================================================
# DATA SERIALIZATION & NORMALIZATION
# ------------------------------------------------------------------------------
# Handles the efficient saving of DataFrames to disk using the Apache Parquet
# format, which offers massive columnar compression and extremely fast read times.
# Also calculates the global normalization statistics (mean/std/min/max) across
# the training set, which is absolutely required for training neural networks.
# ==============================================================================

import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
import json
from .runner import SimulationResult
from .scenario import Scenario


def save_trajectory(
    result: SimulationResult, scenario: Scenario, output_path: Path
) -> None:
    """
    Save the continuous pipeline simulation trajectory to a Parquet file.
    Optionally includes the massive 2D spatio-temporal matrices (P_node_X, F_seg_Y)
    if detailed inspection is requested by the configuration.
    """

    # 1. Base Boundary Node Columns Dictionary
    data_dict = {
        "time_s": result.times,
        "inlet_pressure_Pa": result.inlet_pressure,
        "inlet_flow_kg_s": result.inlet_flow,
        "inlet_temperature_K": result.inlet_temperature,
        "outlet_pressure_Pa": result.outlet_pressure,
        "outlet_flow_kg_s": result.outlet_flow,
        "outlet_temperature_K": result.outlet_temperature,
        "linepack_kg": result.linepack,
    }

    # 2. Append internal spatial nodes if they were saved in the result
    if result.full_pressures is not None:
        for i in range(result.full_pressures.shape[0]):
            data_dict[f"P_node_{i}"] = result.full_pressures[i, :]
    if result.full_mass_flows is not None:
        for i in range(result.full_mass_flows.shape[0]):
            data_dict[f"F_seg_{i}"] = result.full_mass_flows[i, :]
    if result.full_temperatures is not None:
        for i in range(result.full_temperatures.shape[0]):
            data_dict[f"T_node_{i}"] = result.full_temperatures[i, :]

    # 3. Store scenario definition in the Parquet file's custom metadata header
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pydict(data_dict)
    custom_metadata = {b"scenario": json.dumps(scenario.to_dict()).encode()}
    table = table.replace_schema_metadata(custom_metadata)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)


def save_metadata(config_dict: Dict[str, Any], output_dir: Path) -> None:
    """Archive the generation configuration used to create this dataset."""
    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    with open(meta_dir / "generation_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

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
    result: SimulationResult, 
    scenario: Scenario, 
    output_path: Path
) -> None:
    """
    Save the continuous pipeline simulation trajectory to a Parquet file.
    Optionally includes the massive 2D spatio-temporal matrices (P_node_X, F_seg_Y) 
    if detailed inspection is requested by the configuration.
    """
    
    # 1. Base Boundary Node Columns
    df = pd.DataFrame({
        'time_s': result.times,
        'kba_pressure_Pa': result.kba_pressure,
        'kba_flow_kg_s': result.kba_flow,
        'kba_temperature_K': result.kba_temperature,
        'hrm_pressure_Pa': result.hrm_pressure,
        'hrm_flow_kg_s': result.hrm_flow,
        'hrm_temperature_K': result.hrm_temperature,
        'linepack_kg': result.linepack
    })
    
    # Net boundary mass flow: positive = net inflow (packing), negative = net outflow (unpacking)
    # NOTE: This is NOT the actual linepack rate d(linepack)/dt, but rather the instantaneous
    # difference between inlet and outlet mass flows. Due to gas compressibility and wave
    # propagation delays, the actual linepack change rate differs from this quantity.
    df['net_boundary_flow_kg_s'] = df['kba_flow_kg_s'] - df['hrm_flow_kg_s']
    
    # 2. Append internal spatial nodes if they were saved in the result
    extra_cols = {}
    if result.full_pressures is not None:
        for i in range(result.full_pressures.shape[0]):
            extra_cols[f'P_node_{i}'] = result.full_pressures[i, :]
    if result.full_mass_flows is not None:
        for i in range(result.full_mass_flows.shape[0]):
            extra_cols[f'F_seg_{i}'] = result.full_mass_flows[i, :]
    if result.full_temperatures is not None:
        for i in range(result.full_temperatures.shape[0]):
            extra_cols[f'T_node_{i}'] = result.full_temperatures[i, :]

    if extra_cols:
        extra_df = pd.DataFrame(extra_cols)
        df = pd.concat([df, extra_df], axis=1)
    
    # 3. Store scenario definition in the Parquet file's custom metadata header
    # This ensures a Parquet file is completely self-describing and independent.
    metadata = {
        'scenario': json.dumps(scenario.to_dict())
    }
    
    # Pandas to_parquet doesn't expose custom metadata easily, so we drop down to pyarrow
    import pyarrow as pa
    import pyarrow.parquet as pq
    
    table = pa.Table.from_pandas(df)
    
    # Merge existing pyarrow metadata (pandas indices) with our custom JSON
    custom_metadata = table.schema.metadata or {}
    custom_metadata.update({k.encode(): v.encode() for k, v in metadata.items()})
    
    table = table.replace_schema_metadata(custom_metadata)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)

def save_metadata(config_dict: Dict[str, Any], output_dir: Path) -> None:
    """Archive the generation configuration used to create this dataset."""
    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    
    with open(meta_dir / "generation_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

def compute_and_save_normalization(manifest_dir: Path) -> None:
    """
    Iterate over the entire TRAIN split (ignoring Validation and Test) to compute
    the global mean, standard deviation, min, and max for every physical variable.
    
    Context:
    Neural networks struggle to learn if inputs range from 1e-3 to 1e7. By calculating 
    these statistics now, downstream ML frameworks can trivially apply StandardScaling 
    or MinMaxScaling to the dataset.
    """
    try:
        manifest_path = manifest_dir / "manifest.parquet"
        if not manifest_path.exists():
            return
            
        df = pd.read_parquet(manifest_path)
        
        # CRITICAL: We only normalize based on the training split. 
        # Normalizing using the test split would constitute data leakage.
        train_cases = df[(df['split'] == 'train') & (df['status'] == 'ACCEPTED')]
        print(f"Found {len(train_cases)} accepted training trajectories for normalization.")
        
        if train_cases.empty:
            return
            
        all_data = []
        for out_path in train_cases['output_path']:
            try:
                p = Path(out_path)
                if not p.is_absolute():
                    # Check if it exists relative to current working directory first
                    if not p.exists():
                        # Fallback: try relative to manifest_dir
                        p = manifest_dir / p
                    traj = pd.read_parquet(p)
                    all_data.append(traj)
            except Exception as e:
                print(f"Failed to read {out_path} for normalization: {e}")
                
        if not all_data:
            print("WARNING: No training data could be loaded for normalization.")
            return
            
        # Aggregate millions of rows across all training files
        combined = pd.concat(all_data, ignore_index=True)
        cols_to_normalize = [c for c in combined.columns if c != 'time_s']
        
        stats = {}
        for c in cols_to_normalize:
            stats[c] = {
                "mean": float(combined[c].mean()),
                "std": float(combined[c].std()),
                "min": float(combined[c].min()),
                "max": float(combined[c].max()),
                "p05": float(combined[c].quantile(0.05)), # Robust Min
                "p95": float(combined[c].quantile(0.95))  # Robust Max
            }
            
        meta_dir = manifest_dir / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Computed normalization statistics for {len(cols_to_normalize)} columns across {len(all_data)} trajectories.")
        # Save statistics for the PyTorch dataloader to consume later
        with open(meta_dir / "normalization.json", "w") as f:
            json.dump(stats, f, indent=2)
        print("Success: normalization statistics saved.")
    except Exception as e:
        print(f"Error computing normalization: {e}")

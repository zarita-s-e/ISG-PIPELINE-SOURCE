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
    """Save the full simulation trajectory to a Parquet file."""
    
    df = pd.DataFrame({
        'time_s': result.times,
        'kba_pressure_Pa': result.kba_pressure,
        'kba_flow_kg_s': result.kba_flow,
        'kba_temperature_K': result.kba_temperature,
        'hrm_pressure_Pa': result.hrm_pressure,
        'hrm_flow_kg_s': result.hrm_flow,
        'hrm_temperature_K': result.hrm_temperature,
        'inlet_target_kg_s': result.inlet_target_kg_s,
        'outlet_target_kg_s': result.outlet_target_kg_s,
        'linepack_kg': result.linepack
    })
    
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

    
    # Store scenario metadata in the Parquet file's custom metadata
    metadata = {
        'scenario': json.dumps(scenario.to_dict())
    }
    
    # Pandas to_parquet doesn't expose custom metadata easily without pyarrow directly
    import pyarrow as pa
    import pyarrow.parquet as pq
    
    table = pa.Table.from_pandas(df)
    
    # Merge existing metadata with custom
    custom_metadata = table.schema.metadata or {}
    custom_metadata.update({k.encode(): v.encode() for k, v in metadata.items()})
    
    table = table.replace_schema_metadata(custom_metadata)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)

def save_metadata(config_dict: Dict[str, Any], output_dir: Path) -> None:
    """Save global generation metadata."""
    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    
    with open(meta_dir / "generation_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

def compute_and_save_normalization(manifest_dir: Path) -> None:
    """Compute normalization statistics from the train split and save to metadata/normalization.json."""
    manifest_path = manifest_dir / "manifest.parquet"
    if not manifest_path.exists():
        return
        
    df = pd.read_parquet(manifest_path)
    train_cases = df[(df['split'] == 'train') & (df['status'] == 'ACCEPTED')]
    
    if train_cases.empty:
        return
        
    all_data = []
    for out_path in train_cases['output_path']:
        try:
            # Check if file exists, it might be an absolute path or relative
            p = Path(out_path)
            if not p.is_absolute():
                p = manifest_dir / p
            if p.exists():
                traj = pd.read_parquet(p)
                all_data.append(traj)
        except Exception as e:
            print(f"Failed to read {out_path} for normalization: {e}")
            
    if not all_data:
        return
        
    combined = pd.concat(all_data, ignore_index=True)
    cols_to_normalize = [c for c in combined.columns if c != 'time_s']
    
    stats = {}
    for c in cols_to_normalize:
        stats[c] = {
            "mean": float(combined[c].mean()),
            "std": float(combined[c].std()),
            "min": float(combined[c].min()),
            "max": float(combined[c].max()),
            "p05": float(combined[c].quantile(0.05)),
            "p95": float(combined[c].quantile(0.95))
        }
        
    meta_dir = manifest_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    
    with open(meta_dir / "normalization.json", "w") as f:
        json.dump(stats, f, indent=2)

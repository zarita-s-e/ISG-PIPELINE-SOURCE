import pandas as pd
import numpy as np
from typing import Optional, Tuple

def compute_critical_pressure_time(
    trajectory_df: pd.DataFrame, 
    threshold_Pa: float = 40.0 * 1e5 + 101325.0
) -> Optional[float]:
    """
    Find the first time the HRM pressure drops below the critical threshold.
    Returns time in seconds, or None if it never drops.
    """
    critical_mask = trajectory_df['hrm_pressure_Pa'] < threshold_Pa
    if not critical_mask.any():
        return None
        
    idx = critical_mask.idxmax() # First True
    return float(trajectory_df.loc[idx, 'time_s'])

def compute_linepack_recovery_time(
    trajectory_df: pd.DataFrame, 
    initial_linepack: float,
    recovery_criterion: float = 0.95
) -> Optional[float]:
    """
    Find when linepack recovers to X% of initial.
    Only applicable for recovery scenarios.
    """
    target = initial_linepack * recovery_criterion
    
    # We only care about times after it has dropped below target
    dropped = trajectory_df['linepack_kg'] < target
    if not dropped.any():
        return None # Never dropped
        
    first_drop_idx = dropped.idxmax()
    
    # Look for recovery after drop
    post_drop = trajectory_df.loc[first_drop_idx:]
    recovered = post_drop['linepack_kg'] >= target
    
    if not recovered.any():
        return None # Never recovered
        
    rec_idx = recovered.idxmax()
    return float(trajectory_df.loc[rec_idx, 'time_s'])

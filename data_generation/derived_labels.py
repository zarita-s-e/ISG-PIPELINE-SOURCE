# ==============================================================================
# DERIVED MACHINE LEARNING LABELS
# ------------------------------------------------------------------------------
# In addition to continuous trajectory forecasting, the dataset can be used to 
# train classification or regression models predicting specific critical events 
# (e.g., "Time To Trip"). This module computes those scalar labels from the 
# continuous trajectories.
# ==============================================================================

import pandas as pd
import numpy as np
from typing import Optional, Tuple

def compute_critical_pressure_time(
    trajectory_df: pd.DataFrame, 
    threshold_Pa: float = 40.0 * 1e5 + 101325.0
) -> Optional[float]:
    """
    Calculate the exact time (in seconds) when the delivery pressure drops below
    a contractual minimum, triggering an emergency shutdown (trip).
    """
    critical_mask = trajectory_df['hrm_pressure_Pa'] < threshold_Pa
    if not critical_mask.any():
        return None
        
    idx = critical_mask.idxmax() # The first index where the mask evaluates to True
    return float(trajectory_df.loc[idx, 'time_s'])

def compute_linepack_recovery_time(
    trajectory_df: pd.DataFrame, 
    nominal_target_linepack_kg: float,
    recovery_criterion: float = 0.95
) -> Optional[float]:
    """
    Calculate the exact time (in seconds) it takes for the pipeline inventory 
    (Linepack) to recover to X% of its nominal operating target following a depletion event.
    """
    target = nominal_target_linepack_kg * recovery_criterion
    
    # Identify the period where linepack actually drops below the recovery threshold
    dropped = trajectory_df['linepack_kg'] < target
    if not dropped.any():
        return None # The pipeline never depleted enough to need recovery
        
    first_drop_idx = dropped.idxmax()
    
    # Isolate the data after the initial drop to look for the recovery point
    post_drop = trajectory_df.loc[first_drop_idx:]
    recovered = post_drop['linepack_kg'] >= target
    
    if not recovered.any():
        return None # The pipeline depleted but never successfully recovered within the simulation window
        
    rec_idx = recovered.idxmax()
    return float(trajectory_df.loc[rec_idx, 'time_s'])

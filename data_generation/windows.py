import pandas as pd
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass
from .config import WindowsConfig

@dataclass
class MLWindow:
    scenario_id: str
    t_start: float # Reference time 't' (current time)
    mode: str # "forecasting" or "what_if"
    history_df: pd.DataFrame
    target_df: pd.DataFrame
    metadata: Dict[str, Any]

def generate_windows(
    trajectory_df: pd.DataFrame, 
    scenario_id: str,
    config: WindowsConfig
) -> List[MLWindow]:
    """
    Generate ML sliding windows from a continuous trajectory.
    Guarantees no future leakage: inputs are strictly <= t, targets are > t.
    """
    
    # 1. Resample trajectory to ml_sampling_dt (e.g. 60s)
    # Ensure time is monotonically increasing and set as index
    df = trajectory_df.copy()
    
    # Check if time_s is exactly matched to our dt, otherwise interpolate
    t_min = df['time_s'].min()
    t_max = df['time_s'].max()
    
    dt = config.ml_sampling_dt_seconds
    target_times = np.arange(t_min, t_max + dt, dt)
    
    # Interpolate to the exact regular grid
    resampled_df = pd.DataFrame({'time_s': target_times})
    extra_cols = {}
    for col in df.columns:
        if col != 'time_s':
            extra_cols[col] = np.interp(target_times, df['time_s'], df[col])
            
    if extra_cols:
        interp_df = pd.DataFrame(extra_cols)
        resampled_df = pd.concat([resampled_df, interp_df], axis=1)
            
    resampled_df.set_index('time_s', inplace=True)
    
    windows = []
    
    hist_len_s = config.history_length_minutes * 60.0
    fcst_len_s = config.forecast_horizon_minutes * 60.0
    stride_s = config.stride_minutes * 60.0
    
    # t is the "current time" (end of history, start of forecast)
    t_start = t_min + hist_len_s
    t_end = t_max - fcst_len_s
    
    current_t = t_start
    while current_t <= t_end:
        # History: [current_t - hist_len, current_t] (inclusive of current_t)
        # Using floating point safe slicing
        hist_mask = (resampled_df.index >= current_t - hist_len_s - 1e-6) & (resampled_df.index <= current_t + 1e-6)
        history_df = resampled_df.loc[hist_mask].copy()
        
        # Target: (current_t, current_t + fcst_len] (exclusive of current_t, no leakage)
        tgt_mask = (resampled_df.index > current_t + 1e-6) & (resampled_df.index <= current_t + fcst_len_s + 1e-6)
        target_df = resampled_df.loc[tgt_mask].copy()
        
        # Adjust time index to be relative to current_t
        history_df.index = history_df.index - current_t
        target_df.index = target_df.index - current_t
        
        if len(history_df) > 0 and len(target_df) > 0:
            window = MLWindow(
                scenario_id=scenario_id,
                t_start=current_t,
                mode=config.mode if hasattr(config, 'mode') else "forecasting",
                history_df=history_df.reset_index(), # reset index to make time_s a column again
                target_df=target_df.reset_index(),
                metadata={}
            )
            windows.append(window)
            
        current_t += stride_s
        
    return windows

def save_windows(windows: List[MLWindow], output_path: str):
    """Save windows to parquet format (batched by scenario)."""
    if not windows:
        return
        
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    records = []
    for i, w in enumerate(windows):
        # Process history
        hist = w.history_df.copy()
        hist['window_id'] = i
        hist['scenario_id'] = w.scenario_id
        hist['window_t_start'] = w.t_start
        hist['mode'] = w.mode
        hist['partition'] = 'history'
        
        # Process target
        tgt = w.target_df.copy()
        tgt['window_id'] = i
        tgt['scenario_id'] = w.scenario_id
        tgt['window_t_start'] = w.t_start
        tgt['mode'] = w.mode
        tgt['partition'] = 'target'
        
        records.append(hist)
        records.append(tgt)
        
    df = pd.concat(records, ignore_index=True)
    df.to_parquet(output_path, index=False)


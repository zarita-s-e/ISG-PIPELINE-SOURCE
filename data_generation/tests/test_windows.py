import pytest
import pandas as pd
import numpy as np
from data_generation.windows import generate_windows
from data_generation.config import WindowsConfig

def test_generate_windows():
    config = WindowsConfig(
        history_length_minutes=60,
        forecast_horizon_minutes=360,
        stride_minutes=15,
        ml_sampling_dt_seconds=60
    )
    
    # Create dummy trajectory 12 hours long
    times = np.arange(0, 12 * 3600 + 60, 60)
    df = pd.DataFrame({
        'time_s': times,
        'kba_pressure_Pa': np.linspace(6e6, 7e6, len(times))
    })
    
    windows = generate_windows(df, "S000001", config)
    assert len(windows) > 0
    
    # Verify no future leakage
    for w in windows:
        assert w.history_df['time_s'].max() <= 0
        assert w.target_df['time_s'].min() > 0
        assert w.scenario_id == "S000001"

import pytest
import numpy as np
from pathlib import Path

from data_generation.config import load_generation_config
from data_generation.scenario import Scenario
from data_generation.runner import run_single_scenario
from data_generation.validation import validate_result
from data_generation.events import EventDefinition, event_to_schedule

def test_end_to_end_integration():
    config_path = Path(__file__).parent.parent.parent / "configs" / "training_data.yaml"
    
    if not config_path.exists():
        pytest.skip("Config file missing")
        
    config = load_generation_config(config_path)
    
    # Modify config for a fast test
    config.simulator.n_nodes = 10
    
    ic = {
        "mass_flow": 31.7,
        "p_inlet": 7000000.0,
        "p_outlet": 6500000.0,
        "T_inlet": 319.0,
        "T_outlet": 291.0
    }
    
    # Simple stable history
    pre_sched = {
        'times_hr': [0.0, 0.5],
        'values': [31.7, 31.7],
        'transition_time': [0.0, 0.0]
    }
    
    # Simple event
    ev = EventDefinition("kba_flow", 0.5, 31.7, 20.0, 0.1)
    ev_sched = event_to_schedule(ev, 1.0)
    
    s = Scenario(
        scenario_id="TEST_001",
        seed=42,
        scenario_family="kba_reduction",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule=pre_sched,
        event_schedule=ev_sched,
        post_event_schedule=ev_sched,
        simulation_start=0.0,
        event_time=0.5 * 3600,
        simulation_end=1.0 * 3600,
        output_sampling_interval=60.0
    )
    
    res = run_single_scenario(s, config)
    
    assert res.status == "SUCCESS", f"Simulation failed: {res.reason}"
    assert res.times is not None
    assert len(res.times) > 0
    
    val = validate_result(res, s)
    assert val.status == "ACCEPTED"

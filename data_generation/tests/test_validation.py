import pytest
import numpy as np
from data_generation.validation import validate_result
from data_generation.runner import SimulationResult
from data_generation.scenario import Scenario
from data_generation.config import GenerationConfig, SteadyHoldConfig

def get_dummy_config():
    # Helper to return a dummy config for validation
    steady = SteadyHoldConfig(
        duration_minutes=30.0,
        tolerances={'KBA_P': 0.01, 'KBA_Q': 0.01, 'KBA_T': 0.01, 'HRM_P': 0.01, 'HRM_Q': 0.01, 'HRM_T': 0.01, 'linepack': 0.01}
    )
    return GenerationConfig(steady_hold=steady, simulator=None, envelope=None, history=None, events=None, windows=None, splitting=None)

def test_validation_finite():
    # Setup scenario dummy
    ic = {"mass_flow": 30.0, "p_inlet": 5e6, "p_outlet": 4e6, "T_inlet": 300.0, "T_outlet": 290.0}
    scenario = Scenario("S1", 42, "kba_shutdown", "stable", ic, {}, {}, {}, 0, 3600, 7200, 60, "A", 0.0, 0.0, 0.0, {}, "train")
    
    # Valid result
    times = np.array([0, 1])
    res1 = SimulationResult(
        "SUCCESS", "", times,
        np.array([5e6, 5e6]), np.array([30.0, 30.0]), np.array([300.0, 300.0]),
        np.array([4e6, 4e6]), np.array([30.0, 30.0]), np.array([290.0, 290.0]),
        np.array([1e4, 1e4]), 1.0, {}
    )
    
    config = get_dummy_config()
    val1 = validate_result(res1, scenario, config)
    assert val1.status == "ACCEPTED"
    
    # NaN pressure result
    res2 = SimulationResult(
        "SUCCESS", "", times,
        np.array([np.nan, 5e6]), np.array([30.0, 30.0]), np.array([300.0, 300.0]),
        np.array([4e6, 4e6]), np.array([30.0, 30.0]), np.array([290.0, 290.0]),
        np.array([1e4, 1e4]), 1.0, {}
    )
    val2 = validate_result(res2, scenario, config)
    assert val2.status == "REJECTED"
    assert not val2.checks["finite_values"]

def test_validation_temperature_validity():
    ic = {"mass_flow": 30.0, "p_inlet": 5e6, "p_outlet": 4e6, "T_inlet": 300.0, "T_outlet": 290.0}
    scenario = Scenario("S1", 42, "kba_shutdown", "stable", ic, {}, {}, {}, 0, 3600, 7200, 60, "A", 0.0, 0.0, 0.0, {}, "train")
    times = np.array([0, 1])
    res = SimulationResult(
        "SUCCESS", "", times,
        np.array([5e6, 5e6]), np.array([30.0, 30.0]), np.array([10.0, 300.0]), # 10K is too low
        np.array([4e6, 4e6]), np.array([30.0, 30.0]), np.array([290.0, 290.0]),
        np.array([1e4, 1e4]), 1.0, {}
    )
    config = get_dummy_config()
    val = validate_result(res, scenario, config)
    assert val.status == "REJECTED"
    assert not val.checks["temperature_validity"]

def test_validation_state_continuity():
    ic = {"mass_flow": 30.0, "p_inlet": 5e6, "p_outlet": 4e6, "T_inlet": 300.0, "T_outlet": 290.0}
    scenario = Scenario("S1", 42, "kba_shutdown", "stable", ic, {}, {}, {}, 0, 3600, 7200, 60, "A", 0.0, 0.0, 0.0, {}, "train")
    times = np.array([0, 1])
    res = SimulationResult(
        "SUCCESS", "", times,
        np.array([5e6, 10e6]), np.array([30.0, 30.0]), np.array([300.0, 300.0]), # 50 bar jump in 1s
        np.array([4e6, 4e6]), np.array([30.0, 30.0]), np.array([290.0, 290.0]),
        np.array([1e4, 1e4]), 1.0, {}
    )
    config = get_dummy_config()
    val = validate_result(res, scenario, config)
    assert val.status == "REJECTED"
    assert not val.checks["state_continuity"]

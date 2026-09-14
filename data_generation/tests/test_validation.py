import pytest
import numpy as np
from data_generation.simulation.validation import validate_result
from data_generation.simulation.runner import SimulationResult
from data_generation.simulation.scenario import Scenario
from data_generation.config import SimulationConfig, SteadyHoldConfig


def get_dummy_config():
    from pathlib import Path
    from data_generation.config import load_simulation_config

    config_path = Path(__file__).parent.parent / "configs" / "simulation.yaml"
    return load_simulation_config(config_path)


def test_validation_finite():
    # Setup scenario dummy
    ic = {
        "mass_flow": 30.0,
        "p_inlet": 5e6,
        "p_outlet": 4e6,
        "T_inlet": 300.0,
        "T_outlet": 290.0,
    }
    scenario = Scenario(
        scenario_id="S1",
        seed=42,
        scenario_family="inlet_shutdown",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule={},
        event_schedule={},
        post_event_schedule={},
        simulation_start=0,
        event_time=3600,
        simulation_end=7200,
    )

    # Valid result
    times = np.array([0, 7200])
    res1 = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.array([5e6, 5e6]),
        inlet_flow=np.array([30.0, 30.0]),
        inlet_temperature=np.array([300.0, 300.0]),
        outlet_pressure=np.array([4e6, 4e6]),
        outlet_flow=np.array([30.0, 30.0]),
        outlet_temperature=np.array([290.0, 290.0]),
        linepack=np.array([28e6, 28e6]),
        mass_conservation_error=1.0,
        solver_metadata={},
    )

    config = get_dummy_config()
    val1 = validate_result(res1, scenario, config)
    assert val1.status == "ACCEPTED", val1.reason

    # NaN pressure result
    res2 = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.array([np.nan, 5e6]),
        inlet_flow=np.array([30.0, 30.0]),
        inlet_temperature=np.array([300.0, 300.0]),
        outlet_pressure=np.array([4e6, 4e6]),
        outlet_flow=np.array([30.0, 30.0]),
        outlet_temperature=np.array([290.0, 290.0]),
        linepack=np.array([28e6, 28e6]),
        mass_conservation_error=1.0,
        solver_metadata={},
    )
    val2 = validate_result(res2, scenario, config)
    assert val2.status == "REJECTED"
    assert not val2.checks["finite_values"]


def test_validation_temperature_validity():
    ic = {
        "mass_flow": 30.0,
        "p_inlet": 5e6,
        "p_outlet": 4e6,
        "T_inlet": 300.0,
        "T_outlet": 290.0,
    }
    scenario = Scenario(
        scenario_id="S1",
        seed=42,
        scenario_family="inlet_shutdown",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule={},
        event_schedule={},
        post_event_schedule={},
        simulation_start=0,
        event_time=3600,
        simulation_end=7200,
    )
    times = np.array([0, 1])
    res = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.array([5e6, 5e6]),
        inlet_flow=np.array([30.0, 30.0]),
        inlet_temperature=np.array([10.0, 300.0]),  # 10K is too low
        outlet_pressure=np.array([4e6, 4e6]),
        outlet_flow=np.array([30.0, 30.0]),
        outlet_temperature=np.array([290.0, 290.0]),
        linepack=np.array([28e6, 28e6]),
        mass_conservation_error=1.0,
        solver_metadata={},
    )
    config = get_dummy_config()
    val = validate_result(res, scenario, config)
    assert val.status == "REJECTED"
    assert not val.checks["temperature_validity"]


def test_validation_state_continuity():
    ic = {
        "mass_flow": 30.0,
        "p_inlet": 5e6,
        "p_outlet": 4e6,
        "T_inlet": 300.0,
        "T_outlet": 290.0,
    }
    scenario = Scenario(
        scenario_id="S1",
        seed=42,
        scenario_family="inlet_shutdown",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule={},
        event_schedule={},
        post_event_schedule={},
        simulation_start=0,
        event_time=3600,
        simulation_end=7200,
    )
    times = np.array([0, 1])
    res = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.array([5e6, 10e6]),
        inlet_flow=np.array([30.0, 30.0]),
        inlet_temperature=np.array([300.0, 300.0]),  # 50 bar jump in 1s
        outlet_pressure=np.array([4e6, 4e6]),
        outlet_flow=np.array([30.0, 30.0]),
        outlet_temperature=np.array([290.0, 290.0]),
        linepack=np.array([1e4, 1e4]),
        mass_conservation_error=1.0,
        solver_metadata={},
    )
    config = get_dummy_config()
    val = validate_result(res, scenario, config)
    assert val.status == "REJECTED"
    assert not val.checks["state_continuity_pressure"]


def test_numeric_instability_first_30_min():
    ic = {
        "mass_flow": 30.0,
        "p_inlet": 5e6,
        "p_outlet": 4e6,
        "T_inlet": 300.0,
        "T_outlet": 290.0,
    }
    scenario = Scenario(
        scenario_id="S1",
        seed=42,
        scenario_family="inlet_shutdown",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule={},
        event_schedule={},
        post_event_schedule={},
        simulation_start=0,
        event_time=3600,
        simulation_end=7200,
    )
    
    # 2 hours total simulation (0 to 7200s, dt=60s)
    times = np.arange(0, 7260, 60)
    
    # Ringing waveform: alternating +1, -1, +1, -1
    ringing = np.tile([50.0, 10.0], len(times) // 2 + 1)[:len(times)]
    smooth = np.linspace(30.0, 30.0, len(times))

    # Case 1: Ringing in first 30 min (t <= 1800s) -> Should REJECT numeric_instability
    res_bad_start = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.full_like(times, 5e6),
        inlet_flow=ringing,
        inlet_temperature=np.full_like(times, 300.0),
        outlet_pressure=np.full_like(times, 4e6),
        outlet_flow=smooth,
        outlet_temperature=np.full_like(times, 290.0),
        linepack=np.full_like(times, 1e4),
        mass_conservation_error=0.1,
        solver_metadata={},
    )
    config = get_dummy_config()
    val1 = validate_result(res_bad_start, scenario, config)
    assert not val1.checks["numeric_instability"]
    assert val1.status == "REJECTED"

    # Case 2: Smooth in first 30 min, ringing ONLY AFTER 30 min (t > 1800s) -> Should PASS numeric_instability
    flow_bad_later = smooth.copy()
    mask_after_30 = times > 1800
    flow_bad_later[mask_after_30] = ringing[mask_after_30]

    res_good_start = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.full_like(times, 5e6),
        inlet_flow=flow_bad_later,
        inlet_temperature=np.full_like(times, 300.0),
        outlet_pressure=np.full_like(times, 4e6),
        outlet_flow=smooth,
        outlet_temperature=np.full_like(times, 290.0),
        linepack=np.full_like(times, 1e4),
        mass_conservation_error=0.1,
        solver_metadata={},
    )
    val2 = validate_result(res_good_start, scenario, config)
    assert val2.checks["numeric_instability"]


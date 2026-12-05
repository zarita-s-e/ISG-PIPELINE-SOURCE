import pytest
import numpy as np
import sys
from unittest.mock import MagicMock, patch
from pathlib import Path
from data_generation.simulation.runner import run_single_scenario
from data_generation.simulation.scenario import Scenario
from data_generation.config import load_simulation_config


@pytest.fixture
def dummy_config():
    config_path = Path(__file__).parent.parent / "configs" / "simulation.yaml"
    config = load_simulation_config(config_path)
    return config


def test_run_single_scenario_integration(dummy_config):
    scenario = Scenario(
        "S1",
        42,
        "inlet_shutdown",
        "stable",
        {
            "mass_flow": 30.0,
            "T_inlet": 319.15,
            "T_outlet": 291.0,
            "p_inlet": 7e6,
            "p_outlet": 6.5e6,
        },
        {"times_hr": [0, 1], "values": [30.0, 30.0], "transition_time": [0, 0]},
        {"times_hr": [1, 1.1], "values": [30.0, 0.0], "transition_time": [0, 0.1]},
        {"times_hr": [1.1, 2], "values": [0.0, 0.0], "transition_time": [0, 0]},
        0,
        3600,
        7200,
        60,
        "train",
    )

    # We mock the simulation engine entirely so tests run cleanly without the real solver
    with patch("data_generation.simulation.runner.pipeline_engine") as mock_engine:
        # Define what run_pipeline_simulation returns
        times = np.arange(0, 7200, 60)
        n_nodes = 40
        mock_results = {
            "times": times,
            "pressures": np.full((n_nodes, len(times)), 6.5e6),
            "mass_flows": np.full((n_nodes, len(times)), 30.0),
            "temperatures": np.full((n_nodes, len(times)), 300.0),
            "line_pack": np.full(len(times), 10000.0),
            "conservation": {"norm_mean_abs_error": 1.0},
            "solver_info": {"iterations": 5},
        }

        mock_engine.run_pipeline_simulation.return_value = mock_results

        # Mock the Pipeline constructor to return an object with n_nodes = 40
        mock_pipeline = MagicMock()
        mock_pipeline.n_nodes = 40
        mock_engine.Pipeline.return_value = mock_pipeline

        result = run_single_scenario(scenario, dummy_config)

        if result.status != "SUCCESS":
            print(f"FAILED REASON: {result.reason}")
        assert result.status == "SUCCESS"
        assert len(result.times) == len(times)
        assert len(result.inlet_pressure) == len(times)
        assert len(result.outlet_pressure) == len(times)

import pytest
from pathlib import Path
from data_generation.config import (
    load_simulation_config,
    validate_simulation_config,
    SimulationConfig,
)


def test_config_load_and_validate():
    config_path = Path(__file__).parent.parent / "configs" / "simulation.yaml"
    config = load_simulation_config(config_path)
    assert isinstance(config, SimulationConfig)
    validate_simulation_config(config)

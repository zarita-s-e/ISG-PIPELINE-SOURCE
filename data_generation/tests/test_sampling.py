import pytest
import numpy as np
from data_generation.config import load_simulation_config, ParameterSweepConfig, VariableBounds
from data_generation.simulation.distributions import (
    sample_operating_point,
    generate_lhs_operating_points,
    generate_grid_sweep_operating_points,
)
from pathlib import Path


@pytest.fixture
def envelope():
    config_path = Path(__file__).parent.parent / "configs" / "simulation.yaml"
    config = load_simulation_config(config_path)
    return config.envelope


def test_random_sampling(envelope):
    rng = np.random.default_rng(42)
    pt = sample_operating_point(rng, envelope)
    assert (
        envelope.inlet_flow_kg_s.min <= pt["mass_flow"] <= envelope.inlet_flow_kg_s.max
    )
    assert (
        envelope.inlet_pressure_Pa.min
        <= pt["p_inlet"]
        <= envelope.inlet_pressure_Pa.max
    )


def test_lhs_sampling(envelope):
    sweep_config = ParameterSweepConfig(
        roughness_multiplier=VariableBounds(nominal=1.0, min=1.0, max=1.2),
        kc_multiplier=VariableBounds(nominal=1.0, min=1.0, max=1.2),
        inlet_drift_kg_s=VariableBounds(nominal=0.0, min=0.0, max=1.0)
    )
    pts = generate_lhs_operating_points(10, envelope, sweep_config)
    assert len(pts) == 10
    for pt in pts:
        assert (
            envelope.inlet_pressure_Pa.min
            <= pt["p_inlet"]
            <= envelope.inlet_pressure_Pa.max
        )


def test_grid_sweep(envelope):
    # Depending on points_per_dim, total points = points_per_dim ^ (number of non-constant variables)
    pts = generate_grid_sweep_operating_points(envelope, points_per_dim=2)
    assert len(pts) > 0
    # INLET temp is not constant?
    for pt in pts:
        assert (
            envelope.inlet_pressure_Pa.min
            <= pt["p_inlet"]
            <= envelope.inlet_pressure_Pa.max
        )

import pytest
import numpy as np
from data_generation.config import load_generation_config
from data_generation.distributions import sample_operating_point, generate_lhs_operating_points, generate_grid_sweep_operating_points
from pathlib import Path

@pytest.fixture
def envelope():
    config_path = Path(__file__).parent.parent / "configs" / "main.yaml"
    config = load_generation_config(config_path)
    return config.envelope

def test_random_sampling(envelope):
    rng = np.random.default_rng(42)
    pt = sample_operating_point(rng, envelope)
    assert envelope.kba_flow_kg_s.min <= pt["mass_flow"] <= envelope.kba_flow_kg_s.max
    assert envelope.kba_pressure_Pa.min <= pt["p_inlet"] <= envelope.kba_pressure_Pa.max

def test_lhs_sampling(envelope):
    pts = generate_lhs_operating_points(10, envelope)
    assert len(pts) == 10
    for pt in pts:
        assert envelope.kba_flow_kg_s.min <= pt["mass_flow"] <= envelope.kba_flow_kg_s.max

def test_grid_sweep(envelope):
    # Depending on points_per_dim, total points = points_per_dim ^ (number of non-constant variables)
    pts = generate_grid_sweep_operating_points(envelope, points_per_dim=2)
    assert len(pts) > 0
    # KBA temp is not constant?
    for pt in pts:
        assert envelope.kba_flow_kg_s.min <= pt["mass_flow"] <= envelope.kba_flow_kg_s.max

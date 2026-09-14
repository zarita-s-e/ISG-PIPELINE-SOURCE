import pytest
import numpy as np
from data_generation.simulation.history import generate_history
from data_generation.config import VariableBounds


def test_generate_history_stable():
    rng = np.random.default_rng(42)
    bounds = VariableBounds(nominal=30, min=0, max=50)
    times, values, transitions = generate_history(rng, "stable", 1.0, 0.5, 30.0, bounds)

    assert len(times) == len(values) == len(transitions)
    assert times[0] == 0.0
    assert times[1] == 0.5
    assert times[-1] == 1.5
    assert values[-1] == 30.0
    # Values should be close to 30
    assert all(29.0 < v < 31.0 for v in values)


def test_generate_history_ramp():
    rng = np.random.default_rng(42)
    bounds = VariableBounds(nominal=30, min=0, max=50)
    times, values, transitions = generate_history(rng, "ramp", 1.0, 0.5, 30.0, bounds)

    assert len(times) == 6

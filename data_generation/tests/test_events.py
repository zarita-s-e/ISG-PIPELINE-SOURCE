import pytest
import numpy as np
from data_generation.events import generate_event
from data_generation.config import VariableBounds, OperatingEnvelope

def test_generate_event_kba_shutdown():
    rng = np.random.default_rng(42)
    bounds = VariableBounds(nominal=30, min=0, max=50)
    envelope = OperatingEnvelope(
        kba_flow_kg_s=bounds,
        hrm_flow_kg_s=bounds,
        kba_pressure_Pa=bounds,
        kba_temperature_K=bounds,
        hrm_pressure_Pa=bounds,
        hrm_temperature_K=bounds,
        hrm_trip_pressure_barg=40.0
    )
    event = generate_event(rng, "kba_shutdown", 30.0, envelope, 1.0, 5.0, parameters={"kba_shutdown": {"target_value": 0.0}})
    assert event.event_type == "kba_flow"
    assert event.target_value == 0.0

def test_generate_event_combined_disturbance():
    rng = np.random.default_rng(42)
    bounds = VariableBounds(nominal=30, min=0, max=50)
    envelope = OperatingEnvelope(
        kba_flow_kg_s=bounds,
        hrm_flow_kg_s=bounds,
        kba_pressure_Pa=bounds,
        kba_temperature_K=bounds,
        hrm_pressure_Pa=bounds,
        hrm_temperature_K=bounds,
        hrm_trip_pressure_barg=40.0
    )
    event = generate_event(rng, "combined_disturbance", 30.0, envelope, 1.0, 5.0, parameters={"combined_disturbance": {"max_target_fraction": 0.85}})
    assert event.event_type == "combined"
    assert event.target_value < 30.0 # Flow drops

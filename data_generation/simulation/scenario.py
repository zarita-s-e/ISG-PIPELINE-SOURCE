# ==============================================================================
# SCENARIO DATACLASS DEFINITION
# ------------------------------------------------------------------------------
# This module defines the core `Scenario` dataclass, which serves as the fundamental
# atomic unit of data generation. A Scenario encapsulates everything needed to
# reproduce a specific simulation: random seeds, physical initial conditions,
# dynamic boundary schedules (pre-event, event, post-event), and metadata.
# ==============================================================================

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class Scenario:
    """
    A comprehensive definition of a single pipeline simulation run.
    This class is purely structural (state holding) and contains all the metadata
    required by the `runner.py` to configure and execute the mathematical engine.
    """

    # Unique identifier for the scenario (e.g., "S000001")
    scenario_id: str

    # Master random seed specific to this scenario to guarantee 100% reproducibility
    seed: int

    # The primary transient event type (e.g., "inlet_shutdown", "outlet_withdrawal_change")
    scenario_family: str

    # The pre-event operational pattern (e.g., "stable", "slow_drift", "near_boundary")
    history_pattern: str

    # Dictionary of physical parameters at t=0: {p_inlet, p_outlet, T_inlet, T_outlet}
    initial_conditions: Dict[str, float]

    # Piecewise schedule governing the pipeline before the main event strikes
    pre_event_schedule: Dict[str, Any]

    # Piecewise schedule defining the main transient event itself
    event_schedule: Dict[str, Any]

    # Piecewise schedule defining the recovery or static hold after the event concludes
    post_event_schedule: Dict[str, Any]

    # Absolute simulation start time (usually 0.0 seconds)
    simulation_start: float

    # The exact time (in seconds from start) when the main event initiates
    event_time: float

    # Total simulation duration (t_end) in seconds
    simulation_end: float

    # Classification for ML tasks: "A" = Clean Control/Baseline, "B" = Complex Dynamic History
    scenario_class: str = "A"

    # Mandatory flat steady-state period at the very beginning to let initial transients die out
    steady_hold_duration: float = 1800.0

    # Length of the pre-event historical drift/noise (seconds)
    dynamic_history_duration: float = 0.0

    # Total time before the event (steady_hold_duration + dynamic_history_duration)
    total_pre_incident_duration: float = 1800.0

    # Free-form dictionary for tracking custom flags or ML specific targets
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Simulation physics conditioning parameters (for parameter sweep)
    roughness_multiplier: float = 1.0
    kc_multiplier: float = 1.0
    inlet_drift_kg_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the Scenario object into a standard Python dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "scenario_family": self.scenario_family,
            "history_pattern": self.history_pattern,
            "initial_conditions": self.initial_conditions,
            "pre_event_schedule": self.pre_event_schedule,
            "event_schedule": self.event_schedule,
            "post_event_schedule": self.post_event_schedule,
            "simulation_start": self.simulation_start,
            "event_time": self.event_time,
            "simulation_end": self.simulation_end,
            "scenario_class": self.scenario_class,
            "steady_hold_duration": self.steady_hold_duration,
            "dynamic_history_duration": self.dynamic_history_duration,
            "total_pre_incident_duration": self.total_pre_incident_duration,
            "metadata": self.metadata,
            "roughness_multiplier": self.roughness_multiplier,
            "kc_multiplier": self.kc_multiplier,
            "inlet_drift_kg_s": self.inlet_drift_kg_s,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
        """Deserialize a dictionary back into a Scenario object."""
        # Filter out legacy fields that may exist in old serialized data
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_boundary_conditions(self):
        """
        Translates the abstract dictionary schedules (pre_event, event, post_event)
        into the concrete `BoundaryConditions` objects expected by the transient engine.

        Note: The actual heavy lifting of this translation is handled by the execution
        logic in `runner.py` right before simulation launch.
        """
        # Placeholder for architectural reference.
        from engine.boundary_conditions import BoundaryConditions

        pass

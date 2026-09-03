from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class Scenario:
    scenario_id: str           # e.g., "S000001"
    seed: int                  # Derived from master_seed + scenario_id
    scenario_family: str       # "kba_shutdown", "kba_reduction", etc.
    history_pattern: str       # "stable", "slow_drift", "ramp", etc.
    initial_conditions: Dict[str, float]   # {p_inlet, p_outlet, T_inlet, T_outlet, mass_flow}
    pre_event_schedule: Dict[str, Any]       # Piecewise schedule definition
    event_schedule: Dict[str, Any]           # Event parameters
    post_event_schedule: Dict[str, Any]      # Recovery/future schedule
    simulation_start: float    # typically 0.0
    event_time: float          # seconds from start
    simulation_end: float      # seconds (t_end)
    output_sampling_interval: float  # ML sampling dt
    scenario_class: str = "A"  # "A" (baseline) or "B" (dynamic history)
    steady_hold_duration: float = 1800.0
    dynamic_history_duration: float = 0.0
    total_pre_incident_duration: float = 1800.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    split: str = "unassigned"  # "train", "validation", "test"

    def to_dict(self) -> Dict[str, Any]:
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
            "output_sampling_interval": self.output_sampling_interval,
            "scenario_class": self.scenario_class,
            "steady_hold_duration": self.steady_hold_duration,
            "dynamic_history_duration": self.dynamic_history_duration,
            "total_pre_incident_duration": self.total_pre_incident_duration,
            "metadata": self.metadata,
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scenario":
        return cls(**data)

    def to_boundary_conditions(self):
        """Translates the scenario schedules into the simulator's BoundaryConditions interface."""
        # This will be implemented fully once history and event schedules are defined
        # It relies on Engine/boundary_conditions.py factories
        from engine.boundary_conditions import BoundaryConditions
        # Placeholder implementation for now - runner.py will do the heavy lifting
        pass

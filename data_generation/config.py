# ==============================================================================
# CONFIGURATION PARSER AND DATACLASS DEFINITIONS
# ------------------------------------------------------------------------------
# This script defines the typed Dataclass structures for all configuration
# components (Envelope, Simulator, Events, Windows, Validation).
# It provides the `load_generation_config` function which parses the hierarchical
# YAML files and integrates them with the JSON simulation config, mapping raw
# dictionaries into robust Python objects with strict type checking and validation.
# ==============================================================================
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path


@dataclass
class VariableBounds:
    nominal: float
    min: float
    max: float


@dataclass
class OperatingEnvelope:
    inlet_flow_kg_s: VariableBounds
    inlet_pressure_Pa: VariableBounds
    inlet_temperature_K: VariableBounds
    outlet_flow_kg_s: VariableBounds
    outlet_pressure_Pa: VariableBounds
    outlet_temperature_K: VariableBounds
    outlet_trip_pressure_barg: float


@dataclass
class SimulatorSettings:
    pvt_file: str
    elevation_file: str
    n_nodes: int
    diameter: float
    roughness: float
    fluid_name: str
    rtol: float
    atol: float
    max_step: float
    kc_multiplier: float
    drift_info: dict
    length: float = 450085.0  # Pipeline length in meters
    t_end: float = 324000.0  # Simulation length in seconds


@dataclass
class HistoryConfig:
    duration_minutes: List[float]
    patterns: Dict[str, float]


@dataclass
class EventsConfig:
    weights: Dict[str, float]
    ramp_minutes: List[float]
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WindowsConfig:
    history_length_minutes: float
    forecast_horizon_minutes: float
    stride_minutes: float
    ml_sampling_dt_seconds: float


@dataclass
class SplittingConfig:
    train: float
    validation: float
    test: float


@dataclass
class SteadyHoldConfig:
    duration_minutes: float
    tolerances: Dict[str, float]


@dataclass
class ParameterSweepConfig:
    """Configurable physics parameter values for simulation conditioning sweep."""
    roughness_multiplier: VariableBounds = field(default_factory=lambda: VariableBounds(nominal=1.0, min=1.0, max=1.0))
    kc_multiplier: VariableBounds = field(default_factory=lambda: VariableBounds(nominal=1.0, min=1.0, max=1.0))
    inlet_drift_kg_s: VariableBounds = field(default_factory=lambda: VariableBounds(nominal=0.0, min=0.0, max=0.0))


@dataclass
class NumericInstabilityThresholds:
    max_flips_per_30_min: float
    max_tv_ratio: float


@dataclass
class ValidationConfig:
    finite_values_enabled: bool
    pressure_min_Pa: float
    pressure_max_Pa: float
    flow_max_absolute_kg_s: float
    temperature_min_K: float
    temperature_max_K: float
    mass_conservation_max_error: float
    boundary_consistency_min_tolerance: float
    boundary_consistency_percent_tolerance: float
    state_continuity_max_dP_dt_Pa_s: float
    linepack_enabled: bool
    linepack_min_tonnes: float
    linepack_max_tonnes: float
    flow_continuity_enabled: bool
    flow_continuity_max_dq_dt: float
    temperature_continuity_enabled: bool
    temperature_continuity_max_dT_dt: float
    flow_reversal_allowed: bool
    flow_reversal_max_reverse_kg_s: float
    max_pressure_drop_enabled: bool
    max_pressure_drop_Pa: float
    min_delivery_pressure_enabled: bool
    min_delivery_pressure_Pa: float
    full_duration_required: bool
    nominal_target_linepack_kg: float
    numeric_instability_enabled: bool
    numeric_instability_thresholds: Dict[str, NumericInstabilityThresholds]


@dataclass
class SimulationConfig:
    """Configuration for Phase 1: Physics simulation and validation only."""

    steady_hold: SteadyHoldConfig
    simulator: SimulatorSettings
    envelope: OperatingEnvelope
    history: HistoryConfig
    events: EventsConfig
    validation: ValidationConfig
    parameter_sweep: ParameterSweepConfig = field(default_factory=ParameterSweepConfig)
    class_a_ratio: float = 0.5
    noise: Dict[str, bool] = field(default_factory=lambda: {"enabled": False})
    units: Dict[str, str] = field(default_factory=dict)
    save_full_state: bool = False


@dataclass
class MLPrepConfig:
    """Configuration for Phase 2: ML dataset preparation."""

    windows: WindowsConfig
    splitting: SplittingConfig
    validation: ValidationConfig


def _parse_variable_bounds(data: dict) -> VariableBounds:
    return VariableBounds(
        nominal=float(data["nominal"]), min=float(data["min"]), max=float(data["max"])
    )


import collections.abc


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = deep_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def _load_yaml_with_includes(yaml_path: Path) -> dict:
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f) or {}

    if "includes" in data:
        base_data = {}
        for include_file in data["includes"]:
            include_path = yaml_path.parent / include_file
            if not include_path.exists():
                raise FileNotFoundError(f"Included config not found: {include_path}")
            include_data = _load_yaml_with_includes(include_path)
            base_data = deep_update(base_data, include_data)

        del data["includes"]
        data = deep_update(base_data, data)

    return data


def load_simulation_config(yaml_path: str | Path) -> SimulationConfig:
    """Load and parse the simulation configuration YAML file with modular include support."""
    yaml_path = Path(yaml_path)
    data = _load_yaml_with_includes(yaml_path)

    import json
    import os

    project_root = Path(__file__).parent.parent
    config_rel_path = data.get(
        "simulation_config_path", "configs/simulation_config.json"
    )
    sim_json_path = project_root / config_rel_path
    with open(sim_json_path, "r") as f:
        sim_data = json.load(f)

    pvt_name = os.path.basename(sim_data["pvt_file"])
    elev_name = os.path.basename(sim_data["elevation_file"])
    pvt_path = str(project_root / "lookup_tables" / pvt_name)
    elev_path = str(project_root / "data" / elev_name)

    simulator = SimulatorSettings(
        pvt_file=pvt_path,
        elevation_file=elev_path,
        n_nodes=int(sim_data["n_nodes"]),
        diameter=float(sim_data["diameter"]),
        roughness=float(sim_data["roughness"]),
        fluid_name=sim_data["fluid_name"],
        rtol=float(sim_data["rtol"]),
        atol=float(sim_data["atol"]),
        max_step=float(sim_data["max_step"]),
        kc_multiplier=float(sim_data.get("kc_multiplier", 1.0)),
        drift_info=sim_data.get("drift_info", {"enabled": False}),
        length=float(sim_data.get("length", 450085.0)),
        t_end=float(sim_data.get("t_end", 324000.0)),
    )

    env_data = data["envelope"]
    envelope = OperatingEnvelope(
        inlet_flow_kg_s=_parse_variable_bounds(env_data["inlet_flow_kg_s"]),
        inlet_pressure_Pa=_parse_variable_bounds(env_data["inlet_pressure_Pa"]),
        inlet_temperature_K=_parse_variable_bounds(env_data["inlet_temperature_K"]),
        outlet_flow_kg_s=_parse_variable_bounds(env_data["outlet_flow_kg_s"]),
        outlet_pressure_Pa=_parse_variable_bounds(env_data["outlet_pressure_Pa"]),
        outlet_temperature_K=_parse_variable_bounds(env_data["outlet_temperature_K"]),
        outlet_trip_pressure_barg=float(env_data["outlet_trip_pressure_barg"]),
    )

    hist_data = data["history"]
    history = HistoryConfig(
        duration_minutes=[float(d) for d in hist_data["duration_minutes"]],
        patterns={k: float(v) for k, v in hist_data["patterns"].items()},
    )

    ev_data = data["events"]
    events = EventsConfig(
        weights={k: float(v) for k, v in ev_data["weights"].items()},
        ramp_minutes=[float(r) for r in ev_data["ramp_minutes"]],
        parameters=ev_data.get("parameters", {}),
    )

    steady_hold_data = data.get("steady_hold", {})
    steady_hold = SteadyHoldConfig(
        duration_minutes=float(steady_hold_data.get("duration_minutes", 30.0)),
        tolerances={
            k: float(v)
            for k, v in steady_hold_data.get(
                "tolerances",
                {
                    "INLET_P": 0.01,
                    "INLET_Q": 0.01,
                    "INLET_T": 0.01,
                    "OUTLET_P": 0.01,
                    "OUTLET_Q": 0.01,
                    "OUTLET_T": 0.01,
                    "linepack": 0.01,
                },
            ).items()
        },
    )

    val = ValidationConfig(
        finite_values_enabled=bool(data.get("finite_values", {}).get("enabled", True)),
        pressure_min_Pa=float(data.get("pressure_bounds", {}).get("min_Pa", 1000000.0)),
        pressure_max_Pa=float(
            data.get("pressure_bounds", {}).get("max_Pa", 10000000.0)
        ),
        flow_max_absolute_kg_s=float(
            data.get("flow_bounds", {}).get("max_absolute_kg_s", 500.0)
        ),
        temperature_min_K=float(data.get("temperature_bounds", {}).get("min_K", 200.0)),
        temperature_max_K=float(data.get("temperature_bounds", {}).get("max_K", 400.0)),
        mass_conservation_max_error=float(
            data.get("mass_conservation", {}).get("max_error_percent", 5.0)
        ),
        boundary_consistency_min_tolerance=float(
            data.get("boundary_consistency", {}).get("min_tolerance_kg_s", 1.0)
        ),
        boundary_consistency_percent_tolerance=float(
            data.get("boundary_consistency", {}).get("percent_tolerance", 0.05)
        ),
        state_continuity_max_dP_dt_Pa_s=float(
            data.get("state_continuity_pressure", {}).get("max_dP_dt_Pa_s", 1000000.0)
        ),
        linepack_enabled=bool(data.get("linepack_bounds", {}).get("enabled", True)),
        linepack_min_tonnes=float(
            data.get("linepack_bounds", {}).get("min_tonnes", 5000.0)
        ),
        linepack_max_tonnes=float(
            data.get("linepack_bounds", {}).get("max_tonnes", 50000.0)
        ),
        flow_continuity_enabled=bool(
            data.get("flow_continuity", {}).get("enabled", True)
        ),
        flow_continuity_max_dq_dt=float(
            data.get("flow_continuity", {}).get("max_dq_dt_kg_s2", 50.0)
        ),
        temperature_continuity_enabled=bool(
            data.get("temperature_continuity", {}).get("enabled", True)
        ),
        temperature_continuity_max_dT_dt=float(
            data.get("temperature_continuity", {}).get("max_dT_dt_K_s", 1.0)
        ),
        flow_reversal_allowed=bool(
            data.get("flow_reversal", {}).get("allow_reversal", True)
        ),
        flow_reversal_max_reverse_kg_s=float(
            data.get("flow_reversal", {}).get("max_reverse_flow_kg_s", -100.0)
        ),
        max_pressure_drop_enabled=bool(
            data.get("max_pressure_drop", {}).get("enabled", True)
        ),
        max_pressure_drop_Pa=float(
            data.get("max_pressure_drop", {}).get("max_drop_Pa", 4000000.0)
        ),
        min_delivery_pressure_enabled=bool(
            data.get("min_delivery_pressure", {}).get("enabled", True)
        ),
        min_delivery_pressure_Pa=float(
            data.get("min_delivery_pressure", {}).get("min_Pa", 3000000.0)
        ),
        full_duration_required=bool(
            data.get("full_duration", {}).get("require_full_duration", True)
        ),
        nominal_target_linepack_kg=float(
            data.get("linepack_bounds", {}).get("nominal_target_kg", 28300115.6)
        ),
        numeric_instability_enabled=bool(
            data.get("numeric_instability", {}).get("enabled", True)
        ),
        numeric_instability_thresholds={
            k: NumericInstabilityThresholds(
                max_flips_per_30_min=float(v.get("max_flips_per_30_min", 100.0)),
                max_tv_ratio=float(v.get("max_tv_ratio", 5.0)),
            )
            for k, v in data.get("numeric_instability", {})
            .get("thresholds", {})
            .items()
        },
    )

    sweep_data = data.get("parameter_sweep", {})
    
    def parse_bounds(b_dict, nom, m_min, m_max):
        if isinstance(b_dict, dict):
            return VariableBounds(
                nominal=float(b_dict.get("nominal", nom)),
                min=float(b_dict.get("min", m_min)),
                max=float(b_dict.get("max", m_max))
            )
        return VariableBounds(nominal=nom, min=m_min, max=m_max)
        
    parameter_sweep = ParameterSweepConfig(
        roughness_multiplier=parse_bounds(sweep_data.get("roughness_multiplier"), 1.0, 1.0, 1.0),
        kc_multiplier=parse_bounds(sweep_data.get("kc_multiplier"), 1.0, 1.0, 1.0),
        inlet_drift_kg_s=parse_bounds(sweep_data.get("inlet_drift_kg_s"), 0.0, 0.0, 0.0),
    )

    return SimulationConfig(
        steady_hold=steady_hold,
        simulator=simulator,
        envelope=envelope,
        history=history,
        events=events,
        validation=val,
        parameter_sweep=parameter_sweep,
        class_a_ratio=float(data.get("class_a_ratio", 0.5)),
        noise=data.get("noise", {"enabled": False}),
        units=data.get("units", {}),
    )


def load_ml_prep_config(yaml_path: str | Path) -> MLPrepConfig:
    """Load only the ML preparation config from a YAML file."""
    yaml_path = Path(yaml_path)
    data = _load_yaml_with_includes(yaml_path)

    win_data = data["windows"]
    windows = WindowsConfig(
        history_length_minutes=float(win_data["history_length_minutes"]),
        forecast_horizon_minutes=float(win_data["forecast_horizon_minutes"]),
        stride_minutes=float(win_data["stride_minutes"]),
        ml_sampling_dt_seconds=float(win_data["ml_sampling_dt_seconds"]),
    )

    split_data = data["splitting"]
    splitting = SplittingConfig(
        train=float(split_data["train"]),
        validation=float(split_data["validation"]),
        test=float(split_data["test"]),
    )

    val = ValidationConfig(
        finite_values_enabled=bool(data.get("finite_values", {}).get("enabled", True)),
        pressure_min_Pa=float(data.get("pressure_bounds", {}).get("min_Pa", 1000000.0)),
        pressure_max_Pa=float(
            data.get("pressure_bounds", {}).get("max_Pa", 10000000.0)
        ),
        flow_max_absolute_kg_s=float(
            data.get("flow_bounds", {}).get("max_absolute_kg_s", 500.0)
        ),
        temperature_min_K=float(data.get("temperature_bounds", {}).get("min_K", 200.0)),
        temperature_max_K=float(data.get("temperature_bounds", {}).get("max_K", 400.0)),
        mass_conservation_max_error=float(
            data.get("mass_conservation", {}).get("max_error_percent", 5.0)
        ),
        boundary_consistency_min_tolerance=float(
            data.get("boundary_consistency", {}).get("min_tolerance_kg_s", 1.0)
        ),
        boundary_consistency_percent_tolerance=float(
            data.get("boundary_consistency", {}).get("percent_tolerance", 0.05)
        ),
        state_continuity_max_dP_dt_Pa_s=float(
            data.get("state_continuity_pressure", {}).get("max_dP_dt_Pa_s", 1000000.0)
        ),
        linepack_enabled=bool(data.get("linepack_bounds", {}).get("enabled", True)),
        linepack_min_tonnes=float(
            data.get("linepack_bounds", {}).get("min_tonnes", 5000.0)
        ),
        linepack_max_tonnes=float(
            data.get("linepack_bounds", {}).get("max_tonnes", 50000.0)
        ),
        flow_continuity_enabled=bool(
            data.get("flow_continuity", {}).get("enabled", True)
        ),
        flow_continuity_max_dq_dt=float(
            data.get("flow_continuity", {}).get("max_dq_dt_kg_s2", 50.0)
        ),
        temperature_continuity_enabled=bool(
            data.get("temperature_continuity", {}).get("enabled", True)
        ),
        temperature_continuity_max_dT_dt=float(
            data.get("temperature_continuity", {}).get("max_dT_dt_K_s", 1.0)
        ),
        flow_reversal_allowed=bool(
            data.get("flow_reversal", {}).get("allow_reversal", True)
        ),
        flow_reversal_max_reverse_kg_s=float(
            data.get("flow_reversal", {}).get("max_reverse_flow_kg_s", -100.0)
        ),
        max_pressure_drop_enabled=bool(
            data.get("max_pressure_drop", {}).get("enabled", True)
        ),
        max_pressure_drop_Pa=float(
            data.get("max_pressure_drop", {}).get("max_drop_Pa", 4000000.0)
        ),
        min_delivery_pressure_enabled=bool(
            data.get("min_delivery_pressure", {}).get("enabled", True)
        ),
        min_delivery_pressure_Pa=float(
            data.get("min_delivery_pressure", {}).get("min_Pa", 3000000.0)
        ),
        full_duration_required=bool(
            data.get("full_duration", {}).get("require_full_duration", True)
        ),
        nominal_target_linepack_kg=float(
            data.get("linepack_bounds", {}).get("nominal_target_kg", 28300115.6)
        ),
        numeric_instability_enabled=bool(
            data.get("numeric_instability", {}).get("enabled", True)
        ),
        numeric_instability_thresholds={
            k: NumericInstabilityThresholds(
                max_flips_per_30_min=float(v.get("max_flips_per_30_min", 100.0)),
                max_tv_ratio=float(v.get("max_tv_ratio", 5.0)),
            )
            for k, v in data.get("numeric_instability", {})
            .get("thresholds", {})
            .items()
        },
    )

    return MLPrepConfig(windows=windows, splitting=splitting, validation=val)


def validate_simulation_config(config: SimulationConfig) -> None:
    """Validate the configuration logic and constraints."""

    # Check probabilities sum to 1
    hist_sum = sum(config.history.patterns.values())
    if abs(hist_sum - 1.0) > 1e-4:
        raise ValueError(f"History pattern weights must sum to 1.0, got {hist_sum}")

    ev_sum = sum(config.events.weights.values())
    if abs(ev_sum - 1.0) > 1e-4:
        raise ValueError(f"Event weights must sum to 1.0, got {ev_sum}")

    # Check variable bounds
    vars_to_check = [
        ("inlet_flow", config.envelope.inlet_flow_kg_s),
        ("inlet_pressure", config.envelope.inlet_pressure_Pa),
        ("inlet_temperature", config.envelope.inlet_temperature_K),
        ("outlet_flow", config.envelope.outlet_flow_kg_s),
        ("outlet_pressure", config.envelope.outlet_pressure_Pa),
        ("outlet_temperature", config.envelope.outlet_temperature_K),
    ]

    for name, bounds in vars_to_check:
        if bounds.min > bounds.max:
            raise ValueError(
                f"Invalid bounds for {name}: min ({bounds.min}) > max ({bounds.max})"
            )
        if not (bounds.min <= bounds.nominal <= bounds.max):
            raise ValueError(
                f"Nominal value for {name} ({bounds.nominal}) is outside bounds [{bounds.min}, {bounds.max}]"
            )

    # Check positive durations
    if any(d <= 0 for d in config.history.duration_minutes):
        raise ValueError("History durations must be positive")
    if any(r < 0 for r in config.events.ramp_minutes):
        raise ValueError("Event ramp durations must be non-negative")
    # Check paths
    pvt_path = Path(config.simulator.pvt_file)
    if not pvt_path.exists():
        raise FileNotFoundError(f"PVT file not found: {pvt_path}")

    elev_path = Path(config.simulator.elevation_file)
    if not elev_path.exists():
        raise FileNotFoundError(f"Elevation file not found: {elev_path}")

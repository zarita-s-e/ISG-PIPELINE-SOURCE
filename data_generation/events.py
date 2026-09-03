from dataclasses import dataclass
import numpy as np
from typing import Dict, Any, Optional

@dataclass
class EventDefinition:
    event_type: str
    event_time_hr: float
    initial_value: float
    target_value: float
    ramp_duration_hr: float
    hold_duration_hr: Optional[float] = None
    recovery_time_hr: Optional[float] = None
    recovery_target: Optional[float] = None

def generate_event(
    rng: np.random.Generator,
    family: str,
    baseline: float,
    envelope: 'OperatingEnvelope',
    event_time_hr: float,
    t_end_hr: float,
    parameters: Optional[Dict[str, Any]] = None
) -> EventDefinition:
    """Generate specific event parameters based on family."""
    
    if parameters is None:
        parameters = {}
        
    family_params = parameters.get(family, {})
    
    # Calculate the absolute maximum ramp allowed by the simulation time remaining
    abs_max_ramp = min(1.0, (t_end_hr - event_time_hr) * 0.5)
    
    # Select the correct bounds based on the event family
    if family.startswith("hrm_"):
        envelope_bounds = envelope.hrm_flow_kg_s
    elif family.startswith("kba_"):
        envelope_bounds = envelope.kba_flow_kg_s
    elif family == "combined_disturbance":
        # For combined disturbances, we should bind target to the intersection of both limits
        # so neither KBA nor HRM violates its envelope.
        from data_generation.config import VariableBounds
        min_f = max(envelope.kba_flow_kg_s.min, envelope.hrm_flow_kg_s.min)
        max_f = min(envelope.kba_flow_kg_s.max, envelope.hrm_flow_kg_s.max)
        envelope_bounds = VariableBounds(nominal=baseline, min=min_f, max=max_f)
    else:
        # Default to KBA bounds for maintenance, etc.
        envelope_bounds = envelope.kba_flow_kg_s
    
    if family == "kba_shutdown":
        # E1 Flow -> 0
        target = float(family_params.get('target_value', 0.0))
        min_ramp = float(family_params.get('min_ramp_hr', 0.01))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', 0.2)))
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    elif family == "kba_reduction":
        # E2 Flow -> reduced
        max_frac = float(family_params.get('max_target_fraction', 0.8))
        min_ramp = float(family_params.get('min_ramp_hr', 0.05))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        target = float(rng.uniform(envelope_bounds.min, baseline * max_frac))
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    elif family == "kba_recovery":
        # E3 Flow -> increased (assumes baseline was low)
        min_frac = float(family_params.get('min_target_fraction', 1.2))
        max_frac = float(family_params.get('max_target_fraction', 5.0)) # 5.0 as safe arbitrary upper multiplier if not bounded by envelope
        min_ramp = float(family_params.get('min_ramp_hr', 0.10))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        
        target_min = min(baseline * min_frac, envelope_bounds.max * 0.99)
        target_max = min(baseline * max_frac, envelope_bounds.max)
        # Ensure target_max >= target_min
        target_max = max(target_min, target_max)
        
        target = float(rng.uniform(target_min, target_max))
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    elif family == "hrm_withdrawal_change":
        # E4 Outlet flow change
        min_ramp = float(family_params.get('min_ramp_hr', 0.01))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        high_frac = float(family_params.get('high_baseline_target_fraction', 0.9))
        low_frac = float(family_params.get('low_baseline_target_fraction', 1.1))
        
        if baseline > (envelope_bounds.max + envelope_bounds.min) / 2:
            target_max = max(envelope_bounds.min * 1.01, baseline * high_frac)
            target = float(rng.uniform(envelope_bounds.min, target_max))
        else:
            target_min = min(baseline * low_frac, envelope_bounds.max * 0.99)
            target = float(rng.uniform(target_min, envelope_bounds.max))
            
        return EventDefinition(
            event_type="hrm_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    elif family == "combined_disturbance":
        # E5 Simultaneous changes
        max_frac = float(family_params.get('max_target_fraction', 0.85))
        min_ramp = float(family_params.get('min_ramp_hr', 0.05))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        target_max = max(envelope_bounds.min * 1.01, baseline * max_frac)
        target = float(rng.uniform(envelope_bounds.min, target_max))
        return EventDefinition(
            event_type="combined",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    elif family == "maintenance_intervention":
        # E6 Event -> wait -> recovery
        min_ramp = float(family_params.get('min_ramp_hr', 0.1))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', 0.5)))
        min_hold = float(family_params.get('min_hold_hr', 1.0))
        max_hold = float(family_params.get('max_hold_hr', 4.0))
        
        target = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        hold = float(rng.uniform(min_hold, max_hold))
        rec_time = event_time_hr + hold
        if rec_time > t_end_hr - 0.5:
            rec_time = t_end_hr - 0.5 # ensure it happens
            
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
            hold_duration_hr=hold,
            recovery_time_hr=rec_time,
            recovery_target=baseline
        )
        
    elif family == "no_event_control":
        # E7 No event
        r_dur = float(family_params.get('ramp_duration_hr', 0.1))
        return EventDefinition(
            event_type="none",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=baseline,
            ramp_duration_hr=r_dur
        )
        
    else:
        raise ValueError(f"Unknown event family: {family}")

def event_to_schedule(
    event: EventDefinition,
    t_end_hr: float
) -> Dict[str, Any]:
    """Convert EventDefinition to piecewise schedule."""
    
    if event.event_type == "none":
        return {
            'times_hr': [event.event_time_hr, t_end_hr],
            'values': [event.initial_value, event.initial_value],
            'transition_time': [0.0, 0.0]
        }
        
    times = [event.event_time_hr, event.event_time_hr + event.ramp_duration_hr]
    values = [event.initial_value, event.target_value]
    transitions = [0.0, event.ramp_duration_hr]
    
    if event.recovery_time_hr is not None and event.recovery_target is not None:
        times.extend([event.recovery_time_hr, event.recovery_time_hr + event.ramp_duration_hr])
        values.extend([event.target_value, event.recovery_target])
        transitions.extend([0.0, event.ramp_duration_hr])
        
    # Extend to end
    times.append(t_end_hr)
    values.append(values[-1])
    transitions.append(0.0)
    
    return {
        'times_hr': times,
        'values': values,
        'transition_time': transitions
    }

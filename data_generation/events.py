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
    envelope_bounds,
    event_time_hr: float,
    t_end_hr: float
) -> EventDefinition:
    """Generate specific event parameters based on family."""
    
    max_ramp = min(1.0, (t_end_hr - event_time_hr) * 0.5)
    
    if family == "kba_shutdown":
        # E1 Flow -> 0
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=0.0,
            ramp_duration_hr=float(rng.uniform(0.01, 0.2)) # fast
        )
        
    elif family == "kba_reduction":
        # E2 Flow -> reduced
        target = float(rng.uniform(envelope_bounds.min, baseline * 0.8))
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(0.05, max_ramp))
        )
        
    elif family == "kba_recovery":
        # E3 Flow -> increased (assumes baseline was low)
        target_min = min(baseline * 1.2, envelope_bounds.max * 0.99)
        target = float(rng.uniform(target_min, envelope_bounds.max))
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(0.1, max_ramp))
        )
        
    elif family == "hrm_withdrawal_change":
        # E4 Outlet flow change
        if baseline > (envelope_bounds.max + envelope_bounds.min) / 2:
            target_max = max(envelope_bounds.min * 1.01, baseline * 0.9)
            target = float(rng.uniform(envelope_bounds.min, target_max))
        else:
            target_min = min(baseline * 1.1, envelope_bounds.max * 0.99)
            target = float(rng.uniform(target_min, envelope_bounds.max))
            
        return EventDefinition(
            event_type="hrm_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(0.01, max_ramp))
        )
        
    elif family == "combined_disturbance":
        # E5 Simultaneous changes
        target_max = max(envelope_bounds.min * 1.01, baseline * 0.85)
        target = float(rng.uniform(envelope_bounds.min, target_max))
        return EventDefinition(
            event_type="combined",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(0.05, max_ramp))
        )
        
    elif family == "maintenance_intervention":
        # E6 Event -> wait -> recovery
        target = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        hold = float(rng.uniform(1.0, 4.0))
        rec_time = event_time_hr + hold
        if rec_time > t_end_hr - 0.5:
            rec_time = t_end_hr - 0.5 # ensure it happens
            
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(0.1, 0.5)),
            hold_duration_hr=hold,
            recovery_time_hr=rec_time,
            recovery_target=baseline
        )
        
    elif family == "no_event_control":
        # E7 No event
        return EventDefinition(
            event_type="none",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=baseline,
            ramp_duration_hr=0.1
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

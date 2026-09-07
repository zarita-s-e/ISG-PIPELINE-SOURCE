# ==============================================================================
# EVENT GENERATION LOGIC
# ------------------------------------------------------------------------------
# This module defines the core logic for synthesizing distinct pipeline transient
# events (e.g., shutdowns, reductions, demand changes). It maps abstract event 
# definitions from the YAML configuration into discrete, mathematical piecewise 
# schedules that the simulation engine can process as dynamic boundary conditions.
# ==============================================================================

from dataclasses import dataclass
import numpy as np
from typing import Dict, Any, Optional

@dataclass
class EventDefinition:
    """
    A structured representation of a pipeline transient event.
    This encapsulates the physical characteristics of the disturbance before
    it gets translated into a pure time-series schedule.
    """
    # The physical boundary affected (e.g., 'kba_flow' for inlet, 'hrm_flow' for outlet, 'combined', 'none')
    event_type: str
    
    # The absolute simulation time (in hours) when the event begins
    event_time_hr: float
    
    # The steady-state or initial baseline flow rate [kg/s] before the event occurs
    initial_value: float
    
    # The intended destination flow rate [kg/s] at the end of the ramp
    target_value: float
    
    # The duration over which the flow transitions from initial_value to target_value [hours]
    ramp_duration_hr: float
    
    # Optional: For maintenance events, the duration the flow stays at target_value [hours]
    hold_duration_hr: Optional[float] = None
    
    # Optional: For events with recovery, the absolute time the recovery ramp begins [hours]
    recovery_time_hr: Optional[float] = None
    
    # Optional: For events with recovery, the final flow rate achieved post-recovery [kg/s]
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
    """
    Generate specific event parameters based on the chosen event family.
    
    Context:
    This function acts as a factory, taking a high-level event family (like 'kba_shutdown')
    and injecting randomness within the defined constraints to produce a unique 
    EventDefinition instance. It guarantees physical validity by strictly adhering 
    to the pipeline's operational envelope.
    """
    
    # Initialize an empty dict if no parameters were provided to avoid NoneType errors
    if parameters is None:
        parameters = {}
        
    # Extract the specific parameters for the chosen event family from the config
    family_params = parameters.get(family, {})
    
    # Calculate the absolute maximum ramp allowed based on the remaining simulation time.
    # We restrict the ramp to at most half the remaining time to ensure the transient 
    # fully develops and settles before the simulation terminates.
    abs_max_ramp = min(1.0, (t_end_hr - event_time_hr) * 0.5)
    
    # Determine which physical boundary constraints apply based on the event name.
    if family.startswith("hrm_"):
        # HRM events are governed by the outlet boundary constraints
        envelope_bounds = envelope.hrm_flow_kg_s
    elif family.startswith("kba_"):
        # KBA events are governed by the inlet boundary constraints
        envelope_bounds = envelope.kba_flow_kg_s
    elif family == "combined_disturbance":
        # For combined disturbances, we must satisfy BOTH boundaries.
        # We calculate the intersection of the inlet and outlet allowable ranges.
        from data_generation.config import VariableBounds
        min_f = max(envelope.kba_flow_kg_s.min, envelope.hrm_flow_kg_s.min)
        max_f = min(envelope.kba_flow_kg_s.max, envelope.hrm_flow_kg_s.max)
        # Create a synthetic boundary object representing the safe intersection
        envelope_bounds = VariableBounds(nominal=baseline, min=min_f, max=max_f)
    else:
        # Default fallback to inlet constraints (e.g., for maintenance, control classes)
        envelope_bounds = envelope.kba_flow_kg_s
    
    # ---------------------------------------------------------
    # E1: KBA Shutdown (Complete Inlet Loss)
    # ---------------------------------------------------------
    if family == "kba_shutdown":
        # The target flow is strictly defined by the config (usually 0.0 kg/s)
        target = float(family_params.get('target_value', 0.0))
        # The minimum time it physically takes to shut the valves
        min_ramp = float(family_params.get('min_ramp_hr', 0.01))
        # The maximum allowable ramp, bounded by the simulation end time
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', 0.2)))
        min_ramp = min(min_ramp, max_r)
        
        # Construct and return the definition
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    # ---------------------------------------------------------
    # E2: KBA Reduction (Partial Inlet Loss)
    # ---------------------------------------------------------
    elif family == "kba_reduction":
        # Determine the lowest fraction of baseline we are willing to drop to
        max_frac = float(family_params.get('max_target_fraction', 0.8))
        min_ramp = float(family_params.get('min_ramp_hr', 0.05))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)
        
        # Sample a target flow uniformly between the absolute envelope minimum 
        # and the calculated maximum fractional baseline.
        target = float(rng.uniform(envelope_bounds.min, baseline * max_frac))
        
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    # ---------------------------------------------------------
    # E3: KBA Recovery (Inlet Flow Increase)
    # ---------------------------------------------------------
    elif family == "kba_recovery":
        # Recovery implies an increase, usually because the baseline was historically low.
        min_frac = float(family_params.get('min_target_fraction', 1.2))
        max_frac = float(family_params.get('max_target_fraction', 5.0)) # 5.0 is a safe arbitrary multiplier
        min_ramp = float(family_params.get('min_ramp_hr', 0.10))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)
        
        # Calculate target bounds, strictly capped by the physical envelope maximum
        target_min = min(baseline * min_frac, envelope_bounds.max * 0.99)
        target_max = min(baseline * max_frac, envelope_bounds.max)
        
        # Edge case protection: ensure max is strictly >= min
        target_max = max(target_min, target_max)
        
        # Sample the target flow rate for the recovery
        target = float(rng.uniform(target_min, target_max))
        
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    # ---------------------------------------------------------
    # E4: HRM Withdrawal Change (Customer Demand Shift)
    # ---------------------------------------------------------
    elif family == "hrm_withdrawal_change":
        min_ramp = float(family_params.get('min_ramp_hr', 0.01))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)
        high_frac = float(family_params.get('high_baseline_target_fraction', 0.9))
        low_frac = float(family_params.get('low_baseline_target_fraction', 1.1))
        
        # Decide whether to increase or decrease demand based on where the baseline sits
        # relative to the envelope center. This prevents sampling impossible targets.
        if baseline > (envelope_bounds.max + envelope_bounds.min) / 2:
            # Baseline is high, so we force a demand reduction
            target_max = max(envelope_bounds.min * 1.01, baseline * high_frac)
            target = float(rng.uniform(envelope_bounds.min, target_max))
        else:
            # Baseline is low, so we force a demand increase
            target_min = min(baseline * low_frac, envelope_bounds.max * 0.99)
            target = float(rng.uniform(target_min, envelope_bounds.max))
            
        return EventDefinition(
            event_type="hrm_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    # ---------------------------------------------------------
    # E5: Combined Disturbance (Simultaneous Changes)
    # ---------------------------------------------------------
    elif family == "combined_disturbance":
        max_frac = float(family_params.get('max_target_fraction', 0.85))
        min_ramp = float(family_params.get('min_ramp_hr', 0.05))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)
        
        # Calculate maximum target, bounded by the intersection envelope
        target_max = max(envelope_bounds.min * 1.01, baseline * max_frac)
        target = float(rng.uniform(envelope_bounds.min, target_max))
        
        return EventDefinition(
            event_type="combined",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r))
        )
        
    # ---------------------------------------------------------
    # E6: Maintenance Intervention (Down, Hold, Recover)
    # ---------------------------------------------------------
    elif family == "maintenance_intervention":
        min_ramp = float(family_params.get('min_ramp_hr', 0.1))
        max_r = min(abs_max_ramp, float(family_params.get('max_ramp_hr', 0.5)))
        min_ramp = min(min_ramp, max_r)
        min_hold = float(family_params.get('min_hold_hr', 1.0))
        max_hold = float(family_params.get('max_hold_hr', 4.0))
        
        # The target maintenance flow can be anything in the envelope
        target = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        
        # The length of time the maintenance lasts
        hold = float(rng.uniform(min_hold, max_hold))
        
        # Calculate when the recovery ramp starts
        rec_time = event_time_hr + hold
        
        # Ensure the recovery fits within the simulation duration
        if rec_time > t_end_hr - 0.5:
            rec_time = t_end_hr - 0.5 
            
        return EventDefinition(
            event_type="kba_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
            hold_duration_hr=hold,
            recovery_time_hr=rec_time,
            recovery_target=baseline # Recover back to original baseline
        )
        
    # ---------------------------------------------------------
    # E7: No Event (Control Class)
    # ---------------------------------------------------------
    elif family == "no_event_control":
        # Represents flat, stable operation (negative control for ML)
        r_dur = float(family_params.get('ramp_duration_hr', 0.1))
        
        return EventDefinition(
            event_type="none",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=baseline, # Target equals initial
            ramp_duration_hr=r_dur
        )
        
    else:
        # Failsafe for unhandled event families
        raise ValueError(f"Unknown event family: {family}")

def event_to_schedule(
    event: EventDefinition,
    t_end_hr: float
) -> Dict[str, Any]:
    """
    Convert an abstract EventDefinition object into a concrete piecewise linear schedule
    that the simulator engine can interpolate.
    
    Context:
    The pipeline simulator requires boundary conditions as vectors of (time, value, transition_duration).
    This function translates the physical event parameters (start time, target, hold, recovery)
    into these explicit mathematical vectors.
    """
    
    # For a non-event, generate a flat line until the end of the simulation
    if event.event_type == "none":
        return {
            'times_hr': [event.event_time_hr, t_end_hr],
            'values': [event.initial_value, event.initial_value],
            'transition_time': [0.0, 0.0]
        }
        
    # Standard Ramp Definition: Initial State -> Ramps to Target State
    times = [event.event_time_hr, event.event_time_hr + event.ramp_duration_hr]
    values = [event.initial_value, event.target_value]
    transitions = [0.0, event.ramp_duration_hr]
    
    # Complex Event Definition: Incorporate Maintenance Recovery if defined
    if event.recovery_time_hr is not None and event.recovery_target is not None:
        # Append the recovery start time and the recovery end time
        times.extend([event.recovery_time_hr, event.recovery_time_hr + event.ramp_duration_hr])
        
        # Append the hold value (target of first ramp) and the final recovery value
        values.extend([event.target_value, event.recovery_target])
        
        # Append the transition durations
        transitions.extend([0.0, event.ramp_duration_hr])
        
    # Finalization: Extend the final value to the absolute end of the simulation
    times.append(t_end_hr)
    values.append(values[-1])
    transitions.append(0.0)
    
    # Return the dictionary format expected by the simulation boundary condition parser
    return {
        'times_hr': times,
        'values': values,
        'transition_time': transitions
    }

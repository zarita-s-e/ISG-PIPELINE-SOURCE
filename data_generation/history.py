import numpy as np
from typing import List, Tuple
from .config import OperatingEnvelope

def generate_history(
    rng: np.random.Generator,
    pattern: str,
    dynamic_duration_hr: float,
    steady_hold_duration_hr: float,
    baseline: float,
    envelope_bounds,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Generate pre-event operating history based on the specified pattern.
    Prepends the mandatory steady hold duration.
    Returns: (times_hr, values, transition_times)
    """
    
    # Start with the mandatory steady hold
    times = [0.0, steady_hold_duration_hr]
    values = [baseline, baseline]
    transitions = [0.0, 0.0]
    
    if dynamic_duration_hr <= 0:
        return times, values, transitions
        
    duration_hr = dynamic_duration_hr
    
    # All histories end at the baseline value right before the event
    if pattern == "stable":
        # H1 Stable: baseline + small-amplitude white noise (simulated by infrequent small steps)
        num_steps = max(1, int(duration_hr * 2))  # e.g., every 30 mins
        dyn_times = np.linspace(0, duration_hr, num_steps).tolist()
        dyn_values = []
        for _ in dyn_times:
            noise = float(rng.normal(0, baseline * 0.01))
            val = np.clip(baseline + noise, envelope_bounds.min, envelope_bounds.max)
            dyn_values.append(float(val))
        dyn_values[0] = baseline # Must start on baseline
        dyn_values[-1] = baseline # Must end on baseline
        dyn_transitions = [0.1] * len(dyn_times)
        
    elif pattern == "slow_drift":
        # H2 Slow drift: linear ramp to baseline
        start_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        dyn_times = [0.0, 0.1, duration_hr]
        dyn_values = [baseline, start_val, baseline]
        dyn_transitions = [0.0, 0.1, duration_hr - 0.1]
        
    elif pattern == "ramp":
        # H3 Ramp: controlled increase/decrease to baseline
        start_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        ramp_start = float(rng.uniform(0.1, duration_hr * 0.5))
        ramp_dur = float(rng.uniform(0.1, duration_hr * 0.3))
        dyn_times = [0.0, 0.1, ramp_start, ramp_start + ramp_dur, duration_hr]
        dyn_values = [baseline, start_val, start_val, baseline, baseline]
        dyn_transitions = [0.0, 0.1, 0.0, ramp_dur, 0.0]
        
    elif pattern == "oscillation":
        # H4 Oscillation: sinusoidal perturbation
        period = float(rng.uniform(0.5, 2.0))
        amplitude = float(rng.uniform(0.01, 0.1)) * baseline
        num_steps = max(2, int(duration_hr / (period / 4)))
        dyn_times = np.linspace(0, duration_hr, num_steps).tolist()
        dyn_values = []
        for t in dyn_times:
            val = baseline + amplitude * np.sin(2 * np.pi * t / period)
            dyn_values.append(float(np.clip(val, envelope_bounds.min, envelope_bounds.max)))
        dyn_values[-1] = baseline
        dyn_transitions = [period/8] * len(dyn_times)
        
    elif pattern == "multiple_disturbances":
        # H5 Multiple disturbances: 2-3 step changes
        num_disturbances = rng.integers(2, 4)
        dyn_times = [0.0]
        dyn_values = [baseline]
        dyn_transitions = [0.0]
        
        step_times = sorted(rng.uniform(0.1, duration_hr - 0.2, num_disturbances))
        for t in step_times:
            val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
            dyn_times.extend([t, t + 0.1])
            dyn_values.extend([dyn_values[-1], val])
            dyn_transitions.extend([0.0, 0.1])
            
        dyn_times.append(duration_hr)
        dyn_values.append(baseline)
        dyn_transitions.append(0.1)
        
    elif pattern == "recovery_before_event":
        # H6 Recovery-before-event: disturbance + partial/full recovery
        disturb_time = float(rng.uniform(0.1, duration_hr * 0.4))
        disturb_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        recover_time = float(rng.uniform(disturb_time + 0.1, duration_hr - 0.1))
        
        dyn_times = [0.0, disturb_time, disturb_time + 0.1, recover_time, recover_time + 0.2, duration_hr]
        dyn_values = [baseline, baseline, disturb_val, disturb_val, baseline, baseline]
        dyn_transitions = [0.0, 0.0, 0.1, 0.0, 0.2, 0.0]
        
    elif pattern == "near_boundary":
        # H7 Near-boundary: operation near configured limit
        limit_val = envelope_bounds.max if rng.random() > 0.5 else envelope_bounds.min
        offset = (envelope_bounds.max - envelope_bounds.min) * 0.05
        near_val = limit_val - offset if limit_val == envelope_bounds.max else limit_val + offset
        
        dyn_times = [0.0, 0.1, duration_hr * 0.8, duration_hr]
        dyn_values = [baseline, near_val, near_val, baseline]
        dyn_transitions = [0.0, 0.1, 0.0, duration_hr * 0.2]
        
    else:
        raise ValueError(f"Unknown history pattern: {pattern}")
        
    # Shift dynamic times by steady_hold_duration_hr and concatenate
    shifted_dyn_times = [t + steady_hold_duration_hr for t in dyn_times]
    
    # Avoid duplicate time point at steady_hold_duration_hr
    if shifted_dyn_times[0] == steady_hold_duration_hr:
        times.extend(shifted_dyn_times[1:])
        values.extend(dyn_values[1:])
        transitions.extend(dyn_transitions[1:])
    else:
        times.extend(shifted_dyn_times)
        values.extend(dyn_values)
        transitions.extend(dyn_transitions)
        
    return times, values, transitions

# ==============================================================================
# PRE-EVENT HISTORICAL PATTERN GENERATION
# ------------------------------------------------------------------------------
# This module synthesizes the operational history leading up to a major event.
# Real-world pipelines are rarely in perfect steady-state before an upset; they
# experience drifts, minor demand swings, and operator adjustments. Generating
# complex pre-event histories prevents the ML model from overfitting to perfect
# steady-state conditions.
# ==============================================================================

import numpy as np
from typing import List, Tuple
from ..config import OperatingEnvelope


def generate_history(
    rng: np.random.Generator,
    pattern: str,
    dynamic_duration_hr: float,
    steady_hold_duration_hr: float,
    baseline: float,
    envelope_bounds,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Generate a time-series schedule representing the pre-event operating history.

    Context:
    The returned schedule is a mathematical piecewise definition (times, values, transitions)
    that the simulator uses to dynamically adjust boundary conditions prior to the main event.
    Every history pattern strictly ends at the designated `baseline` value right before
    the main event strikes, ensuring a seamless transition.

    Args:
        rng: Random number generator.
        pattern: The historical pattern family (e.g., 'stable', 'slow_drift').
        dynamic_duration_hr: Length of time the dynamic history plays out [hours].
        steady_hold_duration_hr: Length of an initial mandatory flat period [hours].
        baseline: The required flow rate exactly when the history ends and the main event begins.
        envelope_bounds: Physical constraints to prevent history patterns from violating limits.

    Returns:
        (times_hr, values, transition_times): Three synchronized lists defining the schedule.
    """

    # All simulations begin with a mandatory strict steady-state hold period.
    # This allows internal pipeline waves from the initial steady-state solver to fully dissipate.
    times = [0.0, steady_hold_duration_hr]
    values = [baseline, baseline]
    transitions = [0.0, 0.0]

    # If no dynamic history is requested, return just the hold period.
    if dynamic_duration_hr <= 0:
        return times, values, transitions

    duration_hr = dynamic_duration_hr

    # Guard against extremely short durations that cause crashes or non-monotonic times
    MIN_DYNAMIC_DURATION_HR = 0.5
    if duration_hr < MIN_DYNAMIC_DURATION_HR:
        # Fall back to stable pattern for very short durations
        pattern = "stable"

    # ---------------------------------------------------------
    # H1: Stable (White Noise Perturbations)
    # ---------------------------------------------------------
    if pattern in ["stable", "fsm_continuous"]:
        # Simulates a stable pipeline that experiences minor random fluctuations
        # due to measurement noise or minor grid instability.
        num_steps = max(1, int(duration_hr * 2))  # e.g., perturb every 30 mins
        dyn_times = np.linspace(0, duration_hr, num_steps).tolist()
        dyn_values = []
        for _ in dyn_times:
            # Synthetic noise removed as per user request
            val = baseline
            dyn_values.append(float(val))

        # Hard constraint: Must start and end exactly on the baseline
        dyn_values[0] = baseline
        dyn_values[-1] = baseline

        # Transitions are sharp (0.1 hrs) to simulate discrete noise jumps
        dyn_transitions = [0.1] * len(dyn_times)

    # ---------------------------------------------------------
    # H2: Slow Drift
    # ---------------------------------------------------------
    elif pattern == "slow_drift":
        # Simulates a gradual operational shift over many hours towards the baseline.
        start_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        dyn_times = [0.0, 0.1, duration_hr]
        dyn_values = [baseline, start_val, baseline]
        # The drift spans almost the entire duration (duration_hr - 0.1)
        dyn_transitions = [0.0, 0.1, duration_hr - 0.1]

    # ---------------------------------------------------------
    # H3: Controlled Ramp
    # ---------------------------------------------------------
    elif pattern == "ramp":
        # Simulates a deliberate operator setpoint change that stabilizes before the main event.
        start_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        ramp_start = float(rng.uniform(0.1, duration_hr * 0.5))
        ramp_dur = float(rng.uniform(0.1, duration_hr * 0.3))

        dyn_times = [0.0, 0.1, ramp_start, ramp_start + ramp_dur, duration_hr]
        dyn_values = [baseline, start_val, start_val, baseline, baseline]
        dyn_transitions = [0.0, 0.1, 0.0, ramp_dur, 0.0]

    # ---------------------------------------------------------
    # H4: Sinusoidal Oscillation
    # ---------------------------------------------------------
    elif pattern == "oscillation":
        # Simulates unstable compressor controllers or periodic demand cycles.
        period = float(rng.uniform(0.5, 2.0))  # Oscillation period (0.5 to 2 hours)
        amplitude = (
            float(rng.uniform(0.01, 0.1)) * baseline
        )  # 1% to 10% amplitude swing
        num_steps = max(2, int(duration_hr / (period / 4)))
        dyn_times = np.linspace(0, duration_hr, num_steps).tolist()

        dyn_values = []
        for t in dyn_times:
            # Calculate sinusoidal value
            val = baseline + amplitude * np.sin(2 * np.pi * t / period)
            dyn_values.append(
                float(np.clip(val, envelope_bounds.min, envelope_bounds.max))
            )

        # Hard constraint: must end on baseline
        dyn_values[-1] = baseline
        dyn_transitions = [period / 8] * len(dyn_times)

    # ---------------------------------------------------------
    # H5: Multiple Step Disturbances
    # ---------------------------------------------------------
    elif pattern == "multiple_disturbances":
        # Simulates several discrete step changes in flow (e.g., opening/closing valves).
        num_disturbances = rng.integers(2, 4)
        dyn_times = [0.0]
        dyn_values = [baseline]
        dyn_transitions = [0.0]

        # Sort disturbance times chronologically
        step_times = sorted(rng.uniform(0.1, duration_hr - 0.2, num_disturbances))
        for t in step_times:
            val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
            # Create a rapid 0.1hr step change
            dyn_times.extend([t, t + 0.1])
            dyn_values.extend([dyn_values[-1], val])
            dyn_transitions.extend([0.0, 0.1])

        # Return to baseline at the end
        dyn_times.append(duration_hr)
        dyn_values.append(baseline)
        dyn_transitions.append(0.1)

    # ---------------------------------------------------------
    # H6: Recovery Before Event
    # ---------------------------------------------------------
    elif pattern == "recovery_before_event":
        # Simulates a disturbance that is corrected by the operator prior to the main event.
        disturb_time = float(rng.uniform(0.1, duration_hr * 0.4))
        disturb_val = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))
        recover_time = float(rng.uniform(disturb_time + 0.1, duration_hr - 0.1))

        dyn_times = [
            0.0,
            disturb_time,
            disturb_time + 0.1,
            recover_time,
            recover_time + 0.2,
            duration_hr,
        ]
        dyn_values = [baseline, baseline, disturb_val, disturb_val, baseline, baseline]
        dyn_transitions = [0.0, 0.0, 0.1, 0.0, 0.2, 0.0]

    # ---------------------------------------------------------
    # H7: Near-Boundary Operation
    # ---------------------------------------------------------
    elif pattern == "near_boundary":
        # Forces the pipeline to operate dangerously close to its physical limits
        # before the main event strikes. Excellent for training robust ML models.
        limit_val = envelope_bounds.max if rng.random() > 0.5 else envelope_bounds.min
        offset = (envelope_bounds.max - envelope_bounds.min) * 0.05

        # Create a value 5% away from the limit
        near_val = (
            limit_val - offset
            if limit_val == envelope_bounds.max
            else limit_val + offset
        )

        ramp_in = min(0.1, duration_hr * 0.1)  # Scale ramp to duration
        dyn_times = [0.0, ramp_in, duration_hr * 0.8, duration_hr]
        dyn_values = [baseline, near_val, near_val, baseline]
        # Spends 80% of the history time near the boundary, then ramps back to baseline
        dyn_transitions = [0.0, ramp_in, 0.0, duration_hr * 0.2]

    else:
        # Failsafe
        raise ValueError(f"Unknown history pattern: {pattern}")

    # ---------------------------------------------------------
    # Re-Alignment and Splicing
    # ---------------------------------------------------------
    # Shift all dynamic history times to occur AFTER the mandatory steady hold period.
    shifted_dyn_times = [t + steady_hold_duration_hr for t in dyn_times]

    # Splice the dynamic history onto the initial hold period, avoiding duplicate time points.
    if shifted_dyn_times[0] == steady_hold_duration_hr:
        times.extend(shifted_dyn_times[1:])
        values.extend(dyn_values[1:])
        transitions.extend(dyn_transitions[1:])
    else:
        times.extend(shifted_dyn_times)
        values.extend(dyn_values)
        transitions.extend(dyn_transitions)

    return times, values, transitions

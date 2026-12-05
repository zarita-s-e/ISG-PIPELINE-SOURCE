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

    # The physical boundary affected (e.g., 'inlet_flow' for inlet, 'outlet_flow' for outlet, 'combined', 'none')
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

    # Optional: For FSM events, the dense arrays of timestamps and flows
    fsm_times_hr: Optional[list] = None
    fsm_values: Optional[list] = None
    fsm_outlet_times_hr: Optional[list] = None
    fsm_outlet_values: Optional[list] = None

    # Optional: Granular stochastic metadata for FSM events
    fsm_metadata: Optional[Dict[str, Any]] = None


def s_curve_ramp(
    start_v: float, end_v: float, duration_mins: float, dt_min: float = 1.0
) -> np.ndarray:
    """Generates a mathematical S-curve to simulate fluid inertia/valve travel."""
    steps = int(duration_mins / dt_min)
    if steps <= 0:
        return np.array([])
    t = np.linspace(-5, 5, steps)
    return start_v + (end_v - start_v) / (1 + np.exp(-t))


def _generate_operational_noise(
    rng, length: int, std_dev: float, sigma: float = 30.0
) -> np.ndarray:
    """Generates smooth operational drift around a set point using Gaussian filtering."""
    if length <= 0:
        return np.array([])

    from scipy.ndimage import gaussian_filter1d

    raw_noise = rng.normal(0, 1.0, length)
    smoothed = gaussian_filter1d(raw_noise, sigma)

    actual_std = np.std(smoothed) if length > 1 else 1.0
    if actual_std > 0:
        smoothed = smoothed * (std_dev / actual_std)

    return smoothed


def _generate_fsm_flows(
    rng,
    current_inlet: float,
    current_outlet: float,
    duration_hr: float,
    dt_min: float,
    params: dict,
    env_inlet,
    env_outlet,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generates continuous flow trace for FSM stochastic scenarios."""
    total_steps = int(duration_hr * 60 / dt_min)
    if total_steps <= 0:
        return np.array([current_inlet]), np.array([current_outlet]), {}

    q_inlet_list = []
    state_sequence = []
    current_step = 0

    state_probs = params.get("state_probs", [0.35, 0.20, 0.35, 0.10])
    flow_severe_low = params.get("flow_severe_low", [70.0, 85.0])
    flow_severe_high = params.get("flow_severe_high", [140.0, 160.0])
    flow_trip_low = params.get("flow_trip_low", [15.0, 30.0])
    flow_nominal_var = params.get("flow_nominal_var", [-4.0, 4.0])

    min_env, max_env = env_inlet.min, env_inlet.max

    dur_nominal = params.get("dur_nominal", [60, 240])
    dur_draft = params.get("dur_draft", [240, 480])
    dur_cycle_hold = params.get("dur_cycle_hold", [120, 360])
    dur_trip_down = params.get("dur_trip_down", [45, 120])

    ramp_nominal = params.get("ramp_nominal", 60)
    ramp_draft_down = params.get("ramp_draft_down", 12)
    ramp_cycle_down = params.get("ramp_cycle_down", 90)
    ramp_cycle_up = params.get("ramp_cycle_up", 90)
    ramp_trip_crash = params.get("ramp_trip_crash", 20)
    ramp_trip_recover = params.get("ramp_trip_recover", 60)

    cycle_count = params.get("cycle_count", [1, 3])

    base_flow = current_inlet
    curr_in = current_inlet
    states = ["NOMINAL", "SUSTAINED_DRAFT", "VOLATILE_CYCLE", "TRIP"]

    # Normalize state probabilities to strictly sum to 1.0 to avoid numpy ValueError
    norm_probs = np.array(state_probs, dtype=float)
    if norm_probs.sum() > 0:
        norm_probs = norm_probs / norm_probs.sum()
    else:
        norm_probs = np.array([1.0, 0.0, 0.0, 0.0])

    while current_step < total_steps:
        state = rng.choice(states, p=norm_probs)

        if state == "NOMINAL":
            dur_steps = int(rng.integers(dur_nominal[0], dur_nominal[1]) / dt_min)
            target = base_flow + rng.uniform(flow_nominal_var[0], flow_nominal_var[1])
            target = np.clip(target, min_env, max_env)

            ramp = s_curve_ramp(curr_in, target, ramp_nominal, dt_min)
            hold = np.full(dur_steps, target)

            q_inlet_list.extend(ramp)
            q_inlet_list.extend(hold)
            curr_in = target

            state_sequence.append(
                {
                    "state": "NOMINAL",
                    "duration_steps": dur_steps,
                    "target_flow": target,
                    "ramp_steps": len(ramp),
                }
            )

            current_step += len(ramp) + len(hold)

        elif state == "SUSTAINED_DRAFT":
            dur_steps = int(rng.integers(dur_draft[0], dur_draft[1]) / dt_min)
            target = rng.uniform(flow_severe_low[0], flow_severe_low[1])
            target = np.clip(target, min_env, max_env)

            ramp = s_curve_ramp(curr_in, target, ramp_draft_down, dt_min)
            hold = np.full(dur_steps, target)

            q_inlet_list.extend(ramp)
            q_inlet_list.extend(hold)
            curr_in = target

            state_sequence.append(
                {
                    "state": "SUSTAINED_DRAFT",
                    "duration_steps": dur_steps,
                    "target_flow": target,
                    "ramp_steps": len(ramp),
                }
            )

            current_step += len(ramp) + len(hold)

        elif state == "VOLATILE_CYCLE":
            num_cycles = rng.integers(cycle_count[0], cycle_count[1] + 1)
            for _ in range(num_cycles):
                low_target = rng.uniform(flow_severe_low[0], flow_severe_low[1])
                low_target = np.clip(low_target, min_env, max_env)
                low_dur = int(
                    rng.integers(dur_cycle_hold[0], dur_cycle_hold[1]) / dt_min
                )
                ramp_down = s_curve_ramp(curr_in, low_target, ramp_cycle_down, dt_min)
                hold_low = np.full(low_dur, low_target)

                q_inlet_list.extend(ramp_down)
                q_inlet_list.extend(hold_low)
                curr_in = low_target

                high_target = rng.uniform(flow_severe_high[0], flow_severe_high[1])
                high_target = np.clip(high_target, min_env, max_env)
                high_dur = int(
                    rng.integers(dur_cycle_hold[0], dur_cycle_hold[1]) / dt_min
                )
                ramp_up = s_curve_ramp(curr_in, high_target, ramp_cycle_up, dt_min)
                hold_high = np.full(high_dur, high_target)

                q_inlet_list.extend(ramp_up)
                q_inlet_list.extend(hold_high)
                curr_in = high_target

                state_sequence.append(
                    {
                        "state": "VOLATILE_CYCLE_HALF",
                        "low_target_flow": low_target,
                        "low_duration_steps": low_dur,
                        "high_target_flow": high_target,
                        "high_duration_steps": high_dur,
                    }
                )

            current_step = len(q_inlet_list)

        elif state == "TRIP":
            trip_target = rng.uniform(flow_trip_low[0], flow_trip_low[1])
            trip_target = np.clip(trip_target, min_env, max_env)
            down_dur = int(rng.integers(dur_trip_down[0], dur_trip_down[1]) / dt_min)

            crash = s_curve_ramp(curr_in, trip_target, ramp_trip_crash, dt_min)
            hold_down = np.full(down_dur, trip_target)
            recover = s_curve_ramp(trip_target, base_flow, ramp_trip_recover, dt_min)

            q_inlet_list.extend(crash)
            q_inlet_list.extend(hold_down)
            q_inlet_list.extend(recover)
            curr_in = base_flow

            state_sequence.append(
                {
                    "state": "TRIP",
                    "trip_target_flow": trip_target,
                    "down_duration_steps": down_dur,
                    "crash_steps": len(crash),
                    "recover_steps": len(recover),
                }
            )

            current_step = len(q_inlet_list)

    # Outlet should have 'way less volatility', so very slow, long-duration small drifts
    q_outlet_list = []
    curr_out = current_outlet
    out_step = 0
    while out_step < total_steps:
        target = current_outlet + rng.uniform(-3.0, 3.0)
        target = np.clip(target, env_outlet.min, env_outlet.max)
        dur = int(rng.uniform(4.0, 8.0) * 60.0 / dt_min)  # hold for 4 to 8 HOURS
        ramp_time = int(rng.uniform(30.0, 60.0) / dt_min)  # very slow ramps

        ramp = np.linspace(
            q_outlet_list[-1] if q_outlet_list else current_outlet, target, ramp_time
        ).tolist()
        hold = [target] * dur
        q_outlet_list.extend(ramp)
        q_outlet_list.extend(hold)
        out_step += len(ramp) + len(hold)

    final_inlet = (
        np.array(q_inlet_list)[:total_steps]
        if len(q_inlet_list) > 0
        else np.array([current_inlet])
    )
    final_outlet = (
        np.array(q_outlet_list)[:total_steps]
        if len(q_outlet_list) > 0
        else np.array([current_outlet])
    )

    noise_std_inlet = params.get("noise_std_inlet", 0.5)
    noise_std_outlet = params.get("noise_std_outlet", 0.5)
    noise_sigma_inlet = params.get("noise_sigma_inlet", 30.0)
    noise_sigma_outlet = params.get("noise_sigma_outlet", 30.0)

    if len(final_inlet) > 1 and noise_std_inlet > 0:
        final_inlet += _generate_operational_noise(
            rng, len(final_inlet), noise_std_inlet, noise_sigma_inlet
        )
        final_inlet = np.clip(final_inlet, env_inlet.min, env_inlet.max)

    if len(final_outlet) > 1 and noise_std_outlet > 0:
        final_outlet += _generate_operational_noise(
            rng, len(final_outlet), noise_std_outlet, noise_sigma_outlet
        )
        final_outlet = np.clip(final_outlet, env_outlet.min, env_outlet.max)

    metadata = {
        "fsm_state_sequence": state_sequence,
        "noise_std_inlet": noise_std_inlet,
        "noise_std_outlet": noise_std_outlet,
        "noise_sigma_inlet": noise_sigma_inlet,
        "noise_sigma_outlet": noise_sigma_outlet,
    }

    return final_inlet, final_outlet, metadata


def generate_event(
    rng: np.random.Generator,
    family: str,
    baseline: float,
    envelope: "OperatingEnvelope",
    event_time_hr: float,
    t_end_hr: float,
    parameters: Optional[Dict[str, Any]] = None,
) -> EventDefinition:
    """
    Generate specific event parameters based on the chosen event family.

    Context:
    This function acts as a factory, taking a high-level event family (like 'inlet_shutdown')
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
    # FIX-02: Removed legacy 1.0 h clamp so configured [ramp_min_h, ramp_max_h] up to 24 h
    # are honored directly.
    abs_max_ramp = max(0.0, (t_end_hr - event_time_hr) * 0.5)

    # Determine which physical boundary constraints apply based on the event name.
    if family.startswith("outlet_"):
        # OUTLET events are governed by the outlet boundary constraints
        envelope_bounds = envelope.outlet_flow_kg_s
    elif family.startswith("inlet_"):
        # INLET events are governed by the inlet boundary constraints
        envelope_bounds = envelope.inlet_flow_kg_s
    elif family == "combined_disturbance":
        # For combined disturbances, we must satisfy BOTH boundaries.
        # We calculate the intersection of the inlet and outlet allowable ranges.
        from data_generation.config import VariableBounds

        min_f = max(envelope.inlet_flow_kg_s.min, envelope.outlet_flow_kg_s.min)
        max_f = min(envelope.inlet_flow_kg_s.max, envelope.outlet_flow_kg_s.max)
        # Create a synthetic boundary object representing the safe intersection
        envelope_bounds = VariableBounds(nominal=baseline, min=min_f, max=max_f)
    else:
        # Default fallback to inlet constraints (e.g., for maintenance, control classes)
        envelope_bounds = envelope.inlet_flow_kg_s

    # ---------------------------------------------------------
    # E1: INLET Shutdown (Complete Inlet Loss with ESD Outlet Protection)
    # ---------------------------------------------------------
    if family == "inlet_shutdown":
        # The target flow is strictly defined by the config (usually 0.0 kg/s)
        target = float(family_params.get("target_value", 0.0))
        target = max(target, envelope_bounds.min)  # Clamp to envelope minimum
        # The minimum time it physically takes to shut the valves
        min_ramp = float(family_params.get("min_ramp_hr", 0.01))
        # The maximum allowable ramp, bounded by the simulation end time
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", 0.2)))
        min_ramp = min(min_ramp, max_r)
        ramp_dur = float(rng.uniform(min_ramp, max_r))

        # ESD Protection: Outlet valve trips/ramps down shortly after inlet shutdown
        # to prevent complete linepack exhaustion and unphysical negative pressure drop.
        outlet_delay = float(rng.uniform(0.05, 0.15))
        outlet_ramp = float(rng.uniform(min_ramp, max_r))

        t_out_start = min(t_end_hr - 0.1, event_time_hr + outlet_delay)
        times_in = [event_time_hr, min(t_end_hr, event_time_hr + ramp_dur)]
        vals_in = [baseline, target]

        times_out = [t_out_start, min(t_end_hr, t_out_start + outlet_ramp)]
        vals_out = [baseline, target]

        return EventDefinition(
            event_type="inlet_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=ramp_dur,
            fsm_times_hr=times_in,
            fsm_values=vals_in,
            fsm_outlet_times_hr=times_out,
            fsm_outlet_values=vals_out,
        )

    # ---------------------------------------------------------
    # E2: INLET Reduction (Partial Inlet Loss)
    # ---------------------------------------------------------
    elif family == "inlet_reduction":
        # Determine the lowest fraction of baseline we are willing to drop to
        max_frac = float(family_params.get("max_target_fraction", 0.8))
        min_ramp = float(family_params.get("min_ramp_hr", 0.05))
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)

        # Sample a target flow uniformly between the absolute envelope minimum
        # and the calculated maximum fractional baseline.
        target_max = max(envelope_bounds.min, baseline * max_frac)
        target = float(rng.uniform(envelope_bounds.min, target_max))

        return EventDefinition(
            event_type="inlet_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
        )

    # ---------------------------------------------------------
    # E3: INLET Recovery (Inlet Flow Increase)
    # ---------------------------------------------------------
    elif family == "inlet_recovery":
        # Recovery implies an increase, usually because the baseline was historically low.
        min_frac = float(family_params.get("min_target_fraction", 1.2))
        max_frac = float(
            family_params.get("max_target_fraction", 5.0)
        )  # 5.0 is a safe arbitrary multiplier
        min_ramp = float(family_params.get("min_ramp_hr", 0.10))
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)

        # Calculate target bounds, strictly capped by the physical envelope maximum
        target_min = min(baseline * min_frac, envelope_bounds.max * 0.99)
        target_max = min(baseline * max_frac, envelope_bounds.max)

        # Edge case protection: ensure max is strictly >= min
        target_max = max(target_min, target_max)

        # Sample the target flow rate for the recovery
        target = float(rng.uniform(target_min, target_max))

        return EventDefinition(
            event_type="inlet_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
        )

    # ---------------------------------------------------------
    # E4: OUTLET Withdrawal Change (Customer Demand Shift)
    # ---------------------------------------------------------
    elif family == "outlet_withdrawal_change":
        min_ramp = float(family_params.get("min_ramp_hr", 0.01))
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)
        high_frac = float(family_params.get("high_baseline_target_fraction", 0.9))
        low_frac = float(family_params.get("low_baseline_target_fraction", 1.1))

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
            event_type="outlet_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
        )

    # ---------------------------------------------------------
    # E5: Combined Disturbance (Simultaneous Changes)
    # ---------------------------------------------------------
    elif family == "combined_disturbance":
        max_frac = float(family_params.get("max_target_fraction", 0.85))
        min_ramp = float(family_params.get("min_ramp_hr", 0.05))
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", abs_max_ramp)))
        min_ramp = min(min_ramp, max_r)

        # Calculate maximum target, bounded by the intersection envelope
        target_max = max(envelope_bounds.min * 1.01, baseline * max_frac)
        target = float(rng.uniform(envelope_bounds.min, target_max))

        return EventDefinition(
            event_type="combined",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=float(rng.uniform(min_ramp, max_r)),
        )

    # ---------------------------------------------------------
    # E6: Maintenance Intervention (Down, Hold, Recover)
    # ---------------------------------------------------------
    elif family == "maintenance_intervention":
        min_ramp = float(family_params.get("min_ramp_hr", 0.1))
        max_r = min(abs_max_ramp, float(family_params.get("max_ramp_hr", 0.5)))
        # Ensure down-ramp + hold + recovery-ramp fit monotonically within [event_time_hr, t_end_hr]
        max_r = min(max_r, max(0.01, (t_end_hr - event_time_hr) * 0.45))
        min_ramp = min(min_ramp, max_r)
        min_hold = float(family_params.get("min_hold_hr", 1.0))
        max_hold = float(family_params.get("max_hold_hr", 4.0))

        # The target maintenance flow can be anything in the envelope
        target = float(rng.uniform(envelope_bounds.min, envelope_bounds.max))

        # The length of time the maintenance lasts
        hold = float(rng.uniform(min_hold, max_hold))
        ramp_dur = float(rng.uniform(min_ramp, max_r))

        # Calculate when the recovery ramp starts
        rec_time = event_time_hr + hold

        # Ensure the recovery ramp completes within the simulation duration
        max_rec_time = t_end_hr - ramp_dur
        if rec_time > max_rec_time:
            rec_time = max_rec_time

        # Guard: recovery must start after initial ramp completes
        rec_time = max(rec_time, event_time_hr + ramp_dur + 0.01)
        if rec_time > max_rec_time:
            rec_time = max_rec_time

        return EventDefinition(
            event_type="inlet_flow",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=ramp_dur,
            hold_duration_hr=hold,
            recovery_time_hr=rec_time,
            recovery_target=baseline,  # Recover back to original baseline
        )

    # ---------------------------------------------------------
    # E7: No Event (Control Class)
    # ---------------------------------------------------------
    elif family == "no_event_control":
        # Represents flat, stable operation (negative control for ML)
        r_dur = float(family_params.get("ramp_duration_hr", 0.1))

        return EventDefinition(
            event_type="none",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=baseline,  # Target equals initial
            ramp_duration_hr=r_dur,
        )

    # ---------------------------------------------------------
    # E8: Stochastic FSM Continuous
    # ---------------------------------------------------------
    elif family == "fsm_continuous":
        duration_hr = t_end_hr - event_time_hr
        dt_min = float(family_params.get("dt_minutes", 1.0))

        flows_in, flows_out, fsm_meta = _generate_fsm_flows(
            rng,
            baseline,
            baseline,
            duration_hr,
            dt_min,
            family_params,
            envelope.inlet_flow_kg_s,
            envelope.outlet_flow_kg_s,
        )

        if len(flows_in) > 0:
            times_in_hr = event_time_hr + np.arange(len(flows_in)) * (dt_min / 60.0)
            target = float(flows_in[-1])
        else:
            times_in_hr = np.array([event_time_hr])
            target = baseline

        if len(flows_out) > 0:
            times_out_hr = event_time_hr + np.arange(len(flows_out)) * (dt_min / 60.0)
        else:
            times_out_hr = np.array([event_time_hr])

        return EventDefinition(
            event_type="fsm_continuous",
            event_time_hr=event_time_hr,
            initial_value=baseline,
            target_value=target,
            ramp_duration_hr=0.0,
            fsm_times_hr=times_in_hr.tolist(),
            fsm_values=flows_in.tolist(),
            fsm_outlet_times_hr=times_out_hr.tolist(),
            fsm_outlet_values=flows_out.tolist(),
            fsm_metadata=fsm_meta,
        )

    else:
        # Failsafe for unhandled event families
        raise ValueError(f"Unknown event family: {family}")


def event_to_schedule(event: EventDefinition, t_end_hr: float) -> Dict[str, Any]:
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
            "times_hr": [event.event_time_hr, t_end_hr],
            "values": [event.initial_value, event.initial_value],
            "transition_time": [0.0, 0.0],
        }

    # For FSM and dual-boundary events, dump the dense arrays
    if event.event_type == "fsm_continuous" or event.fsm_times_hr is not None:

        def build_sched(t_list, v_list):
            times = list(t_list) if t_list else []
            values = list(v_list) if v_list else []
            if len(times) == 0:
                return {
                    "times_hr": [0.0, event.event_time_hr, t_end_hr],
                    "values": [event.initial_value, event.initial_value, event.initial_value],
                    "transition_time": [0.0, 0.0, 0.0],
                }
            
            # Prepend a steady state hold from t=0 to the event start time
            if times[0] > 0.0:
                times.insert(0, 0.0)
                values.insert(0, event.initial_value)

            dt_hr = (times[2] - times[1]) if len(times) > 2 else 0.0
            
            # Steady hold from t=0 to times[1] (event_time_hr) must have transition 0.0.
            # Step transitions for FSM steps after event_time_hr use dt_hr.
            if len(times) > 2:
                transitions = [0.0, 0.0] + [dt_hr] * (len(times) - 3) + [0.0]
            else:
                transitions = [0.0] * len(times)
            
            if times[-1] < t_end_hr - 1e-6:
                times.append(t_end_hr)
                values.append(values[-1])
                transitions.append(0.0)
                
            return {"times_hr": times, "values": values, "transition_time": transitions}

        return {
            "is_dual": True,
            "inlet": build_sched(event.fsm_times_hr, event.fsm_values),
            "outlet": build_sched(event.fsm_outlet_times_hr, event.fsm_outlet_values),
        }

    # Standard Ramp Definition: Initial State -> Ramps to Target State
    times = [event.event_time_hr, event.event_time_hr + event.ramp_duration_hr]
    values = [event.initial_value, event.target_value]
    transitions = [0.0, event.ramp_duration_hr]

    # Complex Event Definition: Incorporate Maintenance Recovery if defined
    if event.recovery_time_hr is not None and event.recovery_target is not None:
        # Append the recovery start time and the recovery end time
        times.extend(
            [event.recovery_time_hr, event.recovery_time_hr + event.ramp_duration_hr]
        )

        # Append the hold value (target of first ramp) and the final recovery value
        values.extend([event.target_value, event.recovery_target])

        # Append the transition durations
        transitions.extend([0.0, event.ramp_duration_hr])

    # Finalization: Extend the final value to the absolute end of the simulation
    times.append(t_end_hr)
    values.append(values[-1])
    transitions.append(0.0)

    # Return the dictionary format expected by the simulation boundary condition parser
    return {"times_hr": times, "values": values, "transition_time": transitions}

import streamlit as st
import yaml
import copy
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import sys

# Ensure data_generation package is in path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from data_generation.simulation.events import generate_event
from data_generation.config import load_simulation_config
from data_generation.simulation.runner import make_absolute_bc

st.set_page_config(page_title="ISG Scenario Configurator", layout="wide")
st.title("Scenario Configurator")

HELP_DICT = {
    # Global / History
    "simulation_length_hr": "Rigorous: Sets the physical integration time (t_end) for the PDE solver, defining the total chronological length of the boundary schedule matrices.\n\nSimple: How many hours the pipeline simulation will actually run in the virtual world.",
    "history_stable": "Rigorous: Initializes the PDE boundary conditions at a constant set-point equal to the sampled nominal operating point for the duration of the history window.\n\nSimple: The pipeline runs perfectly flat and normal before the main event happens.",
    "history_slow_drift": "Rigorous: Applies a low-frequency, low-amplitude linear or polynomial perturbation to the baseline flow, simulating gradual demand accumulation or loss.\n\nSimple: The flow slowly wanders up or down before the main event.",
    "history_ramp": "Rigorous: Enforces a monotonic linear transition from an off-nominal state back to the nominal state over the history window.\n\nSimple: A steady, straight climb or drop leading up to the main event.",
    "history_oscillation": "Rigorous: Superimposes a sinusoidal function onto the nominal baseline to replicate diurnal cyclic demand loads or unstable compressor hunting.\n\nSimple: A wavy, repeating pattern (like daytime peaks and nighttime drops).",
    "history_multiple_disturbances": "Rigorous: Injects a Poisson-distributed sequence of micro-transients with rapid settling times prior to the main event.\n\nSimple: A bumpy, noisy period of small changes before the big event happens.",
    "history_recovery_before_event": "Rigorous: Initializes the system in an asymptotic recovery phase from a severe, unrecorded historical perturbation.\n\nSimple: The pipeline is still recovering from an older problem when the simulation starts.",
    "history_near_boundary": "Rigorous: Forces the nominal baseline sample to exist within the 95th or 5th percentile of the operating envelope limits, minimizing the safety margin.\n\nSimple: The pipeline starts out running dangerously close to its maximum or minimum limits.",
    "history_durations": "Rigorous: The domain of acceptable temporal lengths (in minutes) for the pre-event warmup phase, sampled uniformly during generation.\n\nSimple: How many minutes the 'history' phase lasts before the real event starts.",
    # Event Weights
    "wt_inlet_shutdown": "Rigorous: Probability weight for generating a step-function mass flow boundary condition of 0 kg/s at the inlet node.\n\nSimple: Chance of a total, sudden failure at the inlet compressor.",
    "wt_inlet_reduction": "Rigorous: Probability weight for a partial, sustained negative step or ramp in the inlet boundary mass flow.\n\nSimple: Chance of the inlet gas supply dropping, but not stopping completely.",
    "wt_inlet_recovery": "Rigorous: Probability weight for a positive step or ramp in inlet flow, simulating the recommissioning of upstream compression assets.\n\nSimple: Chance of a sudden surge of gas coming into the pipeline.",
    "wt_outlet_withdrawal_change": "Rigorous: Probability weight for a macroscopic shift in the outlet sink boundary condition, representing grid-scale demand volatility.\n\nSimple: Chance of consumers suddenly demanding much more (or much less) gas.",
    "wt_combined_disturbance": "Rigorous: Probability weight for a multi-nodal transient where both inlet and outlet boundaries undergo simultaneous, uncorrelated shifts.\n\nSimple: Chance of things changing at both ends of the pipeline at the same time.",
    "wt_maintenance_intervention": "Rigorous: Probability weight for a structured three-phase sequence (ramp-down, steady-hold, ramp-up) simulating planned operational downtime.\n\nSimple: Chance of a planned, controlled maintenance event.",
    "wt_no_event_control": "Rigorous: Probability weight for generating a strict zero-variance boundary schedule, used as a control group for model baseline evaluation.\n\nSimple: Chance of nothing happening (a perfectly boring, flat line).",
    "wt_fsm_continuous": "Rigorous: Probability weight for handing boundary control to a continuous Markov-chain Finite State Machine that constantly shifts states.\n\nSimple: Chance of a highly chaotic, constantly changing scenario.",
    "ramp_durations": "Rigorous: The domain of temporal transition lengths (in minutes) for the primary event ramp, defining the steepness of the transient gradient.\n\nSimple: How fast the event happens (a fast crash vs a slow fade).",
    "outlet_trip_pressure_barg": "Rigorous: The absolute lower-bound pressure constraint (in barg) at the delivery node. Breach of this limit triggers a fail-state in the solver.\n\nSimple: The safety limit. If pressure drops below this, the system shuts down (trips).",
    # Specific Event Params (Dynamic)
    "target_value": "Rigorous: The absolute mass flow scalar value (kg/s) that the boundary condition will converge to at the end of the transient ramp.\n\nSimple: The exact flow rate the event will stop at (usually 0 for a shutdown).",
    "min_ramp_hr": "Rigorous: The lower bound of the uniform distribution from which the temporal duration of the transient ramp is sampled.\n\nSimple: The shortest possible time the change will take.",
    "max_ramp_hr": "Rigorous: The upper bound of the uniform distribution from which the temporal duration of the transient ramp is sampled.\n\nSimple: The longest possible time the change will take.",
    "max_target_fraction": "Rigorous: The maximum scaling coefficient applied to the nominal baseline to determine the terminal state of the transient.\n\nSimple: The biggest change allowed (e.g. 0.8 means dropping to 80% of normal).",
    "min_target_fraction": "Rigorous: The minimum scaling coefficient applied to the nominal baseline to determine the terminal state of the transient.\n\nSimple: The smallest change allowed.",
    "high_baseline_target_fraction": "Rigorous: The scaling coefficient applied to force a negative transient when the initial state is near the upper operational boundary.\n\nSimple: How far to drop the flow if it was already running very high.",
    "low_baseline_target_fraction": "Rigorous: The scaling coefficient applied to force a positive transient when the initial state is near the lower operational boundary.\n\nSimple: How far to raise the flow if it was already running very low.",
    "min_hold_hr": "Rigorous: The lower bound for the duration of the steady-state plateau during a multi-phase maintenance intervention.\n\nSimple: The minimum time the pipeline stays in 'maintenance mode'.",
    "max_hold_hr": "Rigorous: The upper bound for the duration of the steady-state plateau during a multi-phase maintenance intervention.\n\nSimple: The maximum time the pipeline stays in 'maintenance mode'.",
    # FSM Params
    "dt_minutes": "Rigorous: The temporal integration step size for the FSM Markov chain evaluation loop.\n\nSimple: How often the chaotic FSM rolls the dice to see what it does next.",
    "state_probs": "Rigorous: The state transition probability matrix governing the Markov chain, normalized to sum to 1.0.\n\nSimple: The chances of jumping to a specific state (like Nominal, Draft, Cycle, or Trip).",
    "flow_severe_low": "Rigorous: The bounding domain for mass flow extraction when the FSM enters an extreme 'draft' or deficit state.\n\nSimple: The lowest flows allowed when the system is struggling.",
    "flow_severe_high": "Rigorous: The bounding domain for mass flow injection when the FSM enters an extreme 'pack' or surplus state.\n\nSimple: The highest flows allowed when the system is packed full of gas.",
    "flow_trip_low": "Rigorous: The extreme lower flow boundaries reserved exclusively for sudden trip states simulating asset failure.\n\nSimple: The crash-level flows when a compressor suddenly dies.",
    "flow_nominal_var": "Rigorous: The variance domain bounding the Brownian motion/random walk applied during structurally stable 'nominal' states.\n\nSimple: The tiny, normal wobbles in flow when everything is fine.",
    "dur_nominal": "Rigorous: The domain for the dwell time (in minutes) the FSM remains locked in a nominal state before evaluating state transitions.\n\nSimple: How long the system stays 'normal' before things get crazy again.",
    "dur_draft": "Rigorous: The domain for the dwell time (in minutes) the FSM remains locked in a deficit draft state.\n\nSimple: How long the system stays in a severe low-flow state.",
    "dur_cycle_hold": "Rigorous: The dwell time for the plateau at the apogee and perigee of an FSM cyclic oscillation.\n\nSimple: How long the wavy cycle holds its peak or trough before turning around.",
    "dur_trip_down": "Rigorous: The dwell time the system remains at trip-level flows before an automated recovery sequence is initiated.\n\nSimple: How long the system stays dead after a crash before recovering.",
    "ramp_nominal": "Rigorous: The gradient duration for a linear transition returning to the nominal state manifold.\n\nSimple: How fast the system recovers back to normal.",
    "ramp_draft_down": "Rigorous: The gradient duration for a transition descending into a severe draft state.\n\nSimple: How fast the system falls into a low-flow state.",
    "ramp_cycle_down": "Rigorous: The descending gradient duration for an FSM oscillation.\n\nSimple: How fast the downward part of a wave happens.",
    "ramp_cycle_up": "Rigorous: The ascending gradient duration for an FSM oscillation.\n\nSimple: How fast the upward part of a wave happens.",
    "ramp_trip_crash": "Rigorous: The hyper-fast gradient duration for a simulated mechanical trip.\n\nSimple: How fast the system crashes during a failure.",
    "ramp_trip_recover": "Rigorous: The gradient duration for the recovery phase following a mechanical trip.\n\nSimple: How fast the system boots back up after a crash.",
    "cycle_count": "Rigorous: An integer scalar dictating the number of full periods executed when the FSM enters a cyclic state.\n\nSimple: How many waves happen during a cycle state.",
    "noise_std_inlet": "Rigorous: The standard deviation (sigma) of the Gaussian white noise vector applied as an additive perturbation to the inlet boundary.\n\nSimple: How big the random operational wobbles are at the inlet.",
    "noise_std_outlet": "Rigorous: The standard deviation (sigma) of the Gaussian white noise vector applied as an additive perturbation to the outlet boundary.\n\nSimple: How big the random operational wobbles are at the outlet.",
    "noise_sigma_inlet": "Rigorous: The standard deviation kernel for the 1D Gaussian filter convolved over the inlet noise vector to attenuate high-frequency signals.\n\nSimple: How smooth the inlet wobbles are. Higher numbers mean very slow, smooth waves.",
    "noise_sigma_outlet": "Rigorous: The standard deviation kernel for the 1D Gaussian filter convolved over the outlet noise vector to attenuate high-frequency signals.\n\nSimple: How smooth the outlet wobbles are. Higher numbers mean very slow, smooth waves.",
    "class_a_ratio": "Rigorous: The fraction of scenarios assigned to a zero-noise baseline for direct evaluation of the underlying solver without stochastic interference.\n\nSimple: The percentage of scenarios that will be perfectly clean and smooth, with no noise.",
}

# Paths
EVENTS_YAML = project_root / "data_generation" / "configs" / "events.yaml"
ENV_YAML = project_root / "data_generation" / "configs" / "envelope.yaml"
SIM_JSON = project_root / "configs" / "simulation_config.json"
SIM_YAML = project_root / "data_generation" / "configs" / "simulation.yaml"


@st.cache_data
def load_full_config():
    return load_simulation_config(SIM_YAML)


def load_events_yaml():
    with open(EVENTS_YAML, "r") as f:
        return yaml.safe_load(f)


def load_env_yaml():
    with open(ENV_YAML, "r") as f:
        return yaml.safe_load(f)


def load_sim_json():
    with open(SIM_JSON, "r") as f:
        return json.load(f)


def load_sim_yaml_raw():
    with open(SIM_YAML, "r") as f:
        return yaml.safe_load(f)


def save_events_yaml(data):
    with open(EVENTS_YAML, "w") as f:
        yaml.dump(data, f, sort_keys=False, default_flow_style=False)


def save_env_yaml(data):
    with open(ENV_YAML, "w") as f:
        yaml.dump(data, f, sort_keys=False, default_flow_style=False)


def save_sim_json(data):
    with open(SIM_JSON, "w") as f:
        json.dump(data, f, indent=2)


def save_sim_yaml_raw(data):
    with open(SIM_YAML, "w") as f:
        yaml.dump(data, f, sort_keys=False, default_flow_style=False)


if "events_config" not in st.session_state:
    st.session_state.events_config = load_events_yaml()

if "env_config" not in st.session_state:
    st.session_state.env_config = load_env_yaml()

if "sim_json" not in st.session_state:
    st.session_state.sim_json = load_sim_json()

if "sim_config" not in st.session_state:
    st.session_state.sim_config = load_full_config()

if "sim_yaml_raw" not in st.session_state:
    st.session_state.sim_yaml_raw = load_sim_yaml_raw()

config = st.session_state.events_config
env_config = st.session_state.env_config
sim_json = st.session_state.sim_json
sim_config = st.session_state.sim_config
sim_yaml_raw = st.session_state.sim_yaml_raw


def normalize_group(keys, changed_key):
    """Callback to normalize a group of sliders to sum to 1.0"""
    changed_val = st.session_state[changed_key]
    other_keys = [k for k in keys if k != changed_key]

    total_other = sum(st.session_state.get(k, 0.0) for k in other_keys)
    target = 1.0 - changed_val

    if target <= 0.0:
        st.session_state[changed_key] = 1.0
        for k in other_keys:
            st.session_state[k] = 0.0
    elif total_other == 0.0:
        for k in other_keys:
            st.session_state[k] = target / len(other_keys)
    else:
        scale = target / total_other
        for k in other_keys:
            st.session_state[k] = st.session_state[k] * scale


st.markdown(
    "Configure the parameters below and see how they affect the generated boundary flow profiles."
)

# Setup Tabs
tab_names = ["Global Parameters", "Event Probabilities", "Operating Envelope"]
event_families = list(config.get("events", {}).get("parameters", {}).keys())
tab_names.extend(event_families)

tabs = st.tabs(tab_names)

# Tab 0: Global Parameters
with tabs[0]:
    st.header("Simulation Settings")
    t_end_sec = sim_json.get("t_end", 172800.0)
    t_end_hr = st.number_input(
        "Scenario Length (hours)",
        min_value=1.0,
        max_value=2000.0,
        value=t_end_sec / 3600.0,
        step=1.0,
        help=HELP_DICT.get("simulation_length_hr", ""),
    )
    sim_json["t_end"] = t_end_hr * 3600.0

    st.markdown("---")
    st.header("History Patterns")
    st.write("Configure the probability distribution of pre-event historical patterns.")
    patterns = config.get("history", {}).get("patterns", {})

    pat_keys = [f"pat_{k}" for k in patterns.keys()]
    for k, v in patterns.items():
        if f"pat_{k}" not in st.session_state:
            st.session_state[f"pat_{k}"] = float(v)

    cols = st.columns(3)
    new_patterns = {}
    for i, pat in enumerate(patterns.keys()):
        key = f"pat_{pat}"
        with cols[i % 3]:
            st.slider(
                f"{pat}",
                0.0,
                1.0,
                key=key,
                on_change=normalize_group,
                args=(pat_keys, key),
                help=HELP_DICT.get(f"history_{pat}", ""),
            )
            new_patterns[pat] = st.session_state[key]

    config["history"]["patterns"] = new_patterns

    st.subheader("Durations (minutes)")
    dur_str = ", ".join(map(str, config.get("history", {}).get("duration_minutes", [])))
    new_dur = st.text_input(
        "History duration possibilities (comma separated)",
        dur_str,
        help=HELP_DICT.get("history_durations", ""),
    )
    try:
        config["history"]["duration_minutes"] = [
            int(x.strip()) for x in new_dur.split(",")
        ]
    except:
        st.error("Invalid format. Use comma-separated integers.")

# Tab 1: Event Probabilities
with tabs[1]:
    st.header("Event Family Weights")
    st.write("Configure the probability of drawing each event family.")
    weights = config.get("events", {}).get("weights", {})

    wt_keys = [f"wt_{k}" for k in weights.keys()]
    for k, v in weights.items():
        if f"wt_{k}" not in st.session_state:
            st.session_state[f"wt_{k}"] = float(v)

    cols = st.columns(3)
    new_weights = {}
    i_col = 0
    for fam in weights.keys():
        key = f"wt_{fam}"

        # Render FSM in its own tab, but keep its value in new_weights
        if fam == "fsm_continuous":
            new_weights[fam] = st.session_state[key]
            continue

        with cols[i_col % 3]:
            st.slider(
                f"{fam}",
                0.0,
                1.0,
                key=key,
                on_change=normalize_group,
                args=(wt_keys, key),
                help=HELP_DICT.get(f"wt_{fam}", ""),
            )
            new_weights[fam] = st.session_state[key]
        i_col += 1

    config["events"]["weights"] = new_weights

    st.subheader("Ramp Durations (minutes)")
    ramp_str = ", ".join(map(str, config.get("events", {}).get("ramp_minutes", [])))
    new_ramp = st.text_input(
        "Main event ramp duration possibilities (comma separated)",
        ramp_str,
        help=HELP_DICT.get("ramp_durations", ""),
    )
    try:
        config["events"]["ramp_minutes"] = [int(x.strip()) for x in new_ramp.split(",")]
    except:
        st.error("Invalid format.")

# Tab 2: Operating Envelope
with tabs[2]:
    st.header("Operating Envelope")
    st.write("Configure the safe operating bounds for the pipeline.")

    envelope = env_config.get("envelope", {})

    for key, val in envelope.items():
        if isinstance(val, dict) and "nominal" in val:
            st.subheader(key)
            cols = st.columns(3)
            with cols[0]:
                val["min"] = st.number_input(
                    f"Min",
                    value=float(val.get("min", 0.0)),
                    key=f"env_{key}_min",
                    help="Rigorous: The absolute lower physical or safety constraint enforced by the PDE solver boundary.\n\nSimple: The lowest possible safe value.",
                )
            with cols[1]:
                val["nominal"] = st.number_input(
                    f"Nominal",
                    value=float(val.get("nominal", 0.0)),
                    key=f"env_{key}_nom",
                    help="Rigorous: The steady-state initial condition target used to calculate the baseline mass balance.\n\nSimple: The normal, ideal operating target.",
                )
            with cols[2]:
                val["max"] = st.number_input(
                    f"Max",
                    value=float(val.get("max", 0.0)),
                    key=f"env_{key}_max",
                    help="Rigorous: The absolute upper physical or safety constraint enforced by the PDE solver boundary.\n\nSimple: The highest possible safe value.",
                )
        elif isinstance(val, (int, float)):
            envelope[key] = st.number_input(
                f"{key}",
                value=float(val),
                key=f"env_{key}",
                help=HELP_DICT.get(key, ""),
            )

# Event specific tabs
rng = np.random.default_rng()

for idx, family in enumerate(event_families):
    with tabs[idx + 3]:
        st.header(f"Family: {family}")

        if family == "fsm_continuous":
            st.markdown("### FSM Global Settings")
            cols_fsm = st.columns(2)
            with cols_fsm[0]:
                class_a_val = float(sim_yaml_raw.get("class_a_ratio", 0.5))
                sim_yaml_raw["class_a_ratio"] = st.slider(
                    "Class A Ratio (Clean Baseline)",
                    0.0,
                    1.0,
                    value=class_a_val,
                    step=0.01,
                    help=HELP_DICT.get("class_a_ratio", ""),
                )
            with cols_fsm[1]:
                wt_keys = [
                    f"wt_{k}"
                    for k in config.get("events", {}).get("weights", {}).keys()
                ]
                key = f"wt_{family}"
                st.slider(
                    "FSM vs Other Events Ratio",
                    0.0,
                    1.0,
                    key=key,
                    on_change=normalize_group,
                    args=(wt_keys, key),
                    help=HELP_DICT.get(f"wt_{family}", ""),
                )
                config["events"]["weights"][family] = st.session_state[key]
            st.markdown("---")

        st.write("Configure the operational parameters for this specific event.")

        # Build UI for parameters
        params = config.get("events", {}).get("parameters", {}).get(family, {})

        if family == "fsm_continuous":
            if "noise_std_inlet" not in params:
                params["noise_std_inlet"] = 0.5
            if "noise_std_outlet" not in params:
                params["noise_std_outlet"] = 0.5
            if "noise_sigma_inlet" not in params:
                params["noise_sigma_inlet"] = 30.0
            if "noise_sigma_outlet" not in params:
                params["noise_sigma_outlet"] = 30.0

        new_params = {}

        cols = st.columns(2)
        i = 0
        for key, val in params.items():
            if isinstance(val, float) or isinstance(val, int):
                with cols[i % 2]:
                    # Guess a sensible range based on the value
                    if "fraction" in key:
                        min_v, max_v = 0.0, 2.0
                        step = 0.01
                    elif (
                        "hr" in key or "minutes" in key or "dur" in key or "ramp" in key
                    ):
                        min_v, max_v = 0.0, 500.0
                        step = 0.1 if isinstance(val, float) else 1
                    elif "noise_sigma" in key:
                        min_v, max_v = 1.0, 120.0
                        step = 1.0
                    elif "noise" in key:
                        min_v, max_v = 0.0, 5.0
                        step = 0.1
                    else:
                        min_v, max_v = 0.0, float(val) * 2 if val > 0 else 100.0
                        step = 0.1

                    # Handle specific overrides to make UI nice
                    if val == 0.0:
                        max_v = 1.0

                    if isinstance(val, int):
                        min_v = int(min_v)
                        max_v = int(max_v)
                        step = int(step) if int(step) > 0 else 1
                    else:
                        min_v = float(min_v)
                        max_v = float(max_v)
                        step = float(step)

                    if "noise" in key:
                        new_params[key] = st.slider(
                            f"{key}",
                            value=val,
                            min_value=min_v,
                            max_value=max_v,
                            step=step,
                            key=f"{family}_{key}",
                            help=HELP_DICT.get(key, ""),
                        )
                    else:
                        new_params[key] = st.number_input(
                            f"{key}",
                            value=val,
                            min_value=min_v,
                            max_value=max_v,
                            step=step,
                            key=f"{family}_{key}",
                            help=HELP_DICT.get(key, ""),
                        )
                i += 1
            elif isinstance(val, list):
                # Is it a probability distribution? (e.g. state_probs)
                is_prob = key == "state_probs" or (
                    all(isinstance(x, float) for x in val)
                    and abs(sum(val) - 1.0) < 0.01
                )

                if is_prob:
                    st.markdown(f"#### {key} (Auto-normalizing probabilities)")
                    prob_keys = [f"prob_{family}_{key}_{j}" for j in range(len(val))]
                    for j, v in enumerate(val):
                        if prob_keys[j] not in st.session_state:
                            st.session_state[prob_keys[j]] = float(v)

                    state_names = (
                        ["Nominal", "Draft", "Cycle", "Trip"]
                        if family == "fsm_continuous" and key == "state_probs"
                        else []
                    )
                    state_helps = (
                        [
                            "Rigorous: The steady-state or variance-bounded target equilibrium.\n\nSimple: Normal, calm operations.",
                            "Rigorous: A sustained negative deficit transient with severe flow reduction.\n\nSimple: A major drop in pressure and flow.",
                            "Rigorous: An oscillating multi-period sine wave superimposed on the boundary.\n\nSimple: A wavy, unstable repeating pattern.",
                            "Rigorous: An extreme, near-zero flow event simulating a mechanical trip, followed by slow recovery.\n\nSimple: A sudden crash or compressor failure.",
                        ]
                        if family == "fsm_continuous" and key == "state_probs"
                        else []
                    )

                    prob_cols = st.columns(len(val))
                    new_probs = []
                    for j in range(len(val)):
                        pk = prob_keys[j]
                        label_str = (
                            f"State {j} ({state_names[j]})"
                            if j < len(state_names)
                            else f"State {j}"
                        )
                        help_str = (
                            state_helps[j]
                            if j < len(state_helps)
                            else HELP_DICT.get("state_probs", "")
                        )

                        with prob_cols[j]:
                            st.slider(
                                label_str,
                                0.0,
                                1.0,
                                key=pk,
                                on_change=normalize_group,
                                args=(prob_keys, pk),
                                help=help_str,
                            )
                            new_probs.append(st.session_state[pk])
                    new_params[key] = new_probs
                    # Make sure the next item goes to a new row properly
                    i += len(val)
                else:
                    with cols[i % 2]:
                        val_str = ", ".join(map(str, val))
                        inp = st.text_input(
                            f"{key} (comma separated)",
                            val_str,
                            key=f"{family}_{key}",
                            help=HELP_DICT.get(key, ""),
                        )
                        try:
                            new_params[key] = [
                                float(x.strip()) if "." in x else int(x.strip())
                                for x in inp.split(",")
                            ]
                        except:
                            new_params[key] = val
                    i += 1
            else:
                new_params[key] = val

        config["events"]["parameters"][family] = new_params

        # Plotting the generated profile
        st.markdown("---")
        st.subheader("Preview Generated Boundary Flows")

        if st.button("Generate Random Preview", key=f"preview_{family}"):
            # Reconstruct EventDefinition using the simulation engine logic
            with st.spinner("Simulating stochastic event generation..."):
                try:
                    # Update sim_config object directly with any new envelope limits so preview is accurate
                    if "inlet_flow_kg_s" in env_config["envelope"]:
                        sim_config.envelope.inlet_flow_kg_s.nominal = env_config[
                            "envelope"
                        ]["inlet_flow_kg_s"]["nominal"]
                        sim_config.envelope.inlet_flow_kg_s.min = env_config[
                            "envelope"
                        ]["inlet_flow_kg_s"]["min"]
                        sim_config.envelope.inlet_flow_kg_s.max = env_config[
                            "envelope"
                        ]["inlet_flow_kg_s"]["max"]

                    if "outlet_flow_kg_s" in env_config["envelope"]:
                        sim_config.envelope.outlet_flow_kg_s.nominal = env_config[
                            "envelope"
                        ]["outlet_flow_kg_s"]["nominal"]
                        sim_config.envelope.outlet_flow_kg_s.min = env_config[
                            "envelope"
                        ]["outlet_flow_kg_s"]["min"]
                        sim_config.envelope.outlet_flow_kg_s.max = env_config[
                            "envelope"
                        ]["outlet_flow_kg_s"]["max"]

                    baseline_flow = sim_config.envelope.inlet_flow_kg_s.nominal

                    t_end_hr = sim_json.get("t_end", 172800) / 3600.0
                    event_time_hr = min(5.0, t_end_hr * 0.1)  # Safe default for preview

                    # Temporarily update the parameters dict to pass to generate_event
                    temp_params = copy.deepcopy(config["events"]["parameters"])

                    event_def = generate_event(
                        rng=rng,
                        family=family,
                        baseline=baseline_flow,
                        envelope=sim_config.envelope,
                        event_time_hr=event_time_hr,
                        t_end_hr=t_end_hr,
                        parameters=temp_params,
                    )

                    from data_generation.simulation.events import event_to_schedule

                    schedules = event_to_schedule(event_def, t_end_hr)

                    if getattr(event_def, "event_type", None) == "fsm_continuous":
                        in_sched = schedules.get("inlet", schedules)
                        out_sched = schedules.get("outlet", schedules)
                    else:
                        is_inlet = "inlet" in family or "combined" in family
                        is_outlet = "outlet" in family or "combined" in family

                        flat_sched = {
                            "times_hr": [0.0, t_end_hr],
                            "values": [baseline_flow, baseline_flow],
                            "transition_time": [0.1, 0.1],
                        }

                        in_sched = schedules if is_inlet else flat_sched
                        out_sched = schedules if is_outlet else flat_sched

                    inlet_func = make_absolute_bc(
                        in_sched["times_hr"],
                        in_sched["values"],
                        in_sched.get("transition_time", 0.1),
                    )
                    outlet_func = make_absolute_bc(
                        out_sched["times_hr"],
                        out_sched["values"],
                        out_sched.get("transition_time", 0.1),
                    )

                    # Evaluate functions over time with exactly 1-minute (1/60 hr) resolution
                    t_eval = np.arange(0, t_end_hr, 1.0 / 60.0)
                    in_vals = [inlet_func(t * 3600.0) for t in t_eval]
                    out_vals = [outlet_func(t * 3600.0) for t in t_eval]

                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=t_eval,
                            y=in_vals,
                            mode="lines",
                            name="INLET Flow",
                            line=dict(color="deepskyblue", width=2),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=t_eval,
                            y=out_vals,
                            mode="lines",
                            name="OUTLET Flow",
                            line=dict(color="#FF9800", width=2),
                        )
                    )

                    fig.update_layout(
                        title=f"Sample Boundary Profiles: {family}",
                        xaxis_title="Time (hours)",
                        yaxis_title="Mass Flow (kg/s)",
                        template="plotly_dark",
                        height=400,
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    import traceback

                    st.error(
                        f"Error generating preview: {str(e)}\n\n{traceback.format_exc()}"
                    )

st.markdown("---")
if st.button("💾 Save All Configurations", type="primary"):
    try:
        save_events_yaml(config)
        save_env_yaml(env_config)
        save_sim_json(sim_json)
        save_sim_yaml_raw(sim_yaml_raw)
        st.success(
            "Successfully saved events.yaml, envelope.yaml, simulation_config.json, and simulation.yaml!"
        )
    except Exception as e:
        st.error(f"Failed to save configurations: {e}")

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
            )
            new_patterns[pat] = st.session_state[key]

    config["history"]["patterns"] = new_patterns

    st.subheader("Durations (minutes)")
    dur_str = ", ".join(map(str, config.get("history", {}).get("duration_minutes", [])))
    new_dur = st.text_input("History duration possibilities (comma separated)", dur_str)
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
            )
            new_weights[fam] = st.session_state[key]
        i_col += 1

    config["events"]["weights"] = new_weights

    st.subheader("Ramp Durations (minutes)")
    ramp_str = ", ".join(map(str, config.get("events", {}).get("ramp_minutes", [])))
    new_ramp = st.text_input(
        "Main event ramp duration possibilities (comma separated)", ramp_str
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
                    f"Min", value=float(val.get("min", 0.0)), key=f"env_{key}_min"
                )
            with cols[1]:
                val["nominal"] = st.number_input(
                    f"Nominal",
                    value=float(val.get("nominal", 0.0)),
                    key=f"env_{key}_nom",
                )
            with cols[2]:
                val["max"] = st.number_input(
                    f"Max", value=float(val.get("max", 0.0)), key=f"env_{key}_max"
                )
        elif isinstance(val, (int, float)):
            envelope[key] = st.number_input(
                f"{key}", value=float(val), key=f"env_{key}"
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
                    0.0, 1.0, value=class_a_val, step=0.01
                )
            with cols_fsm[1]:
                wt_keys = [f"wt_{k}" for k in config.get("events", {}).get("weights", {}).keys()]
                key = f"wt_{family}"
                st.slider(
                    "FSM vs Other Events Ratio",
                    0.0, 1.0, key=key, on_change=normalize_group, args=(wt_keys, key)
                )
                config["events"]["weights"][family] = st.session_state[key]
            st.markdown("---")

        st.write("Configure the operational parameters for this specific event.")

        # Build UI for parameters
        params = config.get("events", {}).get("parameters", {}).get(family, {})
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

                    new_params[key] = st.number_input(
                        f"{key}",
                        value=val,
                        min_value=min_v,
                        max_value=max_v,
                        step=step,
                        key=f"{family}_{key}",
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

                    prob_cols = st.columns(len(val))
                    new_probs = []
                    for j in range(len(val)):
                        pk = prob_keys[j]
                        with prob_cols[j]:
                            st.slider(
                                f"State {j}",
                                0.0,
                                1.0,
                                key=pk,
                                on_change=normalize_group,
                                args=(prob_keys, pk),
                            )
                            new_probs.append(st.session_state[pk])
                    new_params[key] = new_probs
                    # Make sure the next item goes to a new row properly
                    i += len(val)
                else:
                    with cols[i % 2]:
                        val_str = ", ".join(map(str, val))
                        inp = st.text_input(
                            f"{key} (comma separated)", val_str, key=f"{family}_{key}"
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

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

from data_generation.simulation.events import generate_event, event_to_schedule
from data_generation.config import load_simulation_config
from data_generation.simulation.runner import make_absolute_bc

st.set_page_config(
    page_title="PipeTwin-450 Scenario Configuration Dashboard",
    layout="wide",
)

st.title("PipeTwin-450 Scenario Configuration Dashboard")
st.markdown(
    "Centralized parameter management dashboard for synthetic dataset generation, physical validation, and ML preprocessing."
)
st.markdown("---")

# ---------------------------------------------------------
# PATH DEFINITIONS FOR CONFIGURATIONS
# ---------------------------------------------------------
EVENTS_YAML = project_root / "data_generation" / "configs" / "events.yaml"
ENV_YAML = project_root / "data_generation" / "configs" / "envelope.yaml"
VAL_YAML = project_root / "data_generation" / "configs" / "validation.yaml"
WIN_YAML = project_root / "data_generation" / "configs" / "windows.yaml"
SIM_YAML = project_root / "data_generation" / "configs" / "simulation.yaml"
SIM_JSON = project_root / "configs" / "simulation_config.json"

# ---------------------------------------------------------
# HELP DICTIONARY FOR USER-FACING GUIDANCE
# ---------------------------------------------------------
HELP_DICT = {
    # Global & Solver
    "simulation_length_hr": "Rigorous: Sets the physical integration time (t_end) for the PDE solver, defining the total chronological length of the boundary schedule matrices.\n\nSimple: How many hours the pipeline simulation will actually run in the virtual world.",
    "n_nodes": "Rigorous: Spatial discretization grid size for 1D finite-difference ODE formulation.\n\nSimple: Number of computational segments along the pipeline.",
    "max_step": "Rigorous: Maximum allowed internal step size (seconds) for scipy solve_ivp.\n\nSimple: Upper limit on integration time step size.",
    "rtol": "Rigorous: Relative error tolerance for RK45/LSODA ODE integrator.\n\nSimple: Relative numerical precision target.",
    "atol": "Rigorous: Absolute error tolerance for RK45/LSODA ODE integrator.\n\nSimple: Absolute numerical precision target.",
    "kc_multiplier": "Rigorous: Capacitance scaling multiplier for volume linepack response calibration.\n\nSimple: Multiplier adjusting gas accumulation dynamics.",
    "class_a_ratio": "Rigorous: Fraction of clean baseline scenarios generated without stochastic noise perturbations.\n\nSimple: Ratio of smooth, noise-free scenarios.",
    "save_full_state": "Rigorous: Whether to save complete 2D spatio-temporal matrices (nodes x time) to disk.\n\nSimple: Save full profile data across the entire pipeline length.",
    # History Patterns
    "history_stable": "Rigorous: Initializes boundary conditions at constant set-point equal to nominal operating point.\n\nSimple: Flat, steady flow before the event.",
    "history_slow_drift": "Rigorous: Low-frequency linear/polynomial perturbation simulating gradual demand accumulation or loss.\n\nSimple: Slow upward or downward flow drift.",
    "history_ramp": "Rigorous: Monotonic linear transition from off-nominal back to nominal state.\n\nSimple: Steady ramp leading up to the main event.",
    "history_oscillation": "Rigorous: Sinusoidal perturbation replicating diurnal cyclic demand loads or unstable compressor hunting.\n\nSimple: Repeating wavy flow pattern.",
    "history_multiple_disturbances": "Rigorous: Poisson-distributed sequence of micro-transients prior to the main event.\n\nSimple: A series of small bumps before the main event.",
    "history_recovery_before_event": "Rigorous: System starts in asymptotic recovery phase from prior severe perturbation.\n\nSimple: Pipeline recovering from an old issue when simulation starts.",
    "history_near_boundary": "Rigorous: Nominal baseline forced within 95th/5th percentile of envelope limits.\n\nSimple: Simulation starts close to physical safety limits.",
    "history_durations": "Rigorous: Acceptable durations (minutes) for pre-event warmup phase.\n\nSimple: Duration of history phase before main event.",
    # Event Probabilities
    "wt_inlet_shutdown": "Rigorous: Probability weight for step-function mass flow boundary of 0 kg/s at inlet.\n\nSimple: Chance of a total inlet failure.",
    "wt_inlet_reduction": "Rigorous: Probability weight for partial negative step or ramp in inlet mass flow.\n\nSimple: Chance of inlet flow dropping partially.",
    "wt_inlet_recovery": "Rigorous: Probability weight for positive step or ramp in inlet flow.\n\nSimple: Chance of inlet flow surging back up.",
    "wt_outlet_withdrawal_change": "Rigorous: Probability weight for macroscopic shift in outlet sink boundary.\n\nSimple: Chance of customer demand changing suddenly.",
    "wt_combined_disturbance": "Rigorous: Probability weight for simultaneous uncorrelated shifts at both boundaries.\n\nSimple: Chance of changes at both ends at the same time.",
    "wt_maintenance_intervention": "Rigorous: Probability weight for ramp-down, steady-hold, ramp-up maintenance sequence.\n\nSimple: Chance of a planned maintenance sequence.",
    "wt_no_event_control": "Rigorous: Probability weight for zero-variance control group boundary schedule.\n\nSimple: Chance of a perfectly flat control scenario.",
    "wt_fsm_continuous": "Rigorous: Probability weight for continuous Markov-chain FSM boundary control.\n\nSimple: Chance of a chaotic, multi-state Markov event.",
    "ramp_durations": "Rigorous: Transition lengths (minutes) for main event ramp steepness.\n\nSimple: Duration of the main flow transition.",
    # FSM & Event Params
    "target_value": "Rigorous: Absolute mass flow scalar (kg/s) converged to at end of ramp.\n\nSimple: Target flow rate at the end of transition.",
    "min_ramp_hr": "Rigorous: Lower bound for ramp duration distribution in hours.\n\nSimple: Shortest event ramp time.",
    "max_ramp_hr": "Rigorous: Upper bound for ramp duration distribution in hours.\n\nSimple: Longest event ramp time.",
    "max_target_fraction": "Rigorous: Maximum scaling coefficient applied to nominal baseline.\n\nSimple: Maximum fractional change from nominal flow.",
    "min_target_fraction": "Rigorous: Minimum scaling coefficient applied to nominal baseline.\n\nSimple: Minimum fractional change from nominal flow.",
    "dt_minutes": "Rigorous: Integration step size (minutes) for FSM state transitions.\n\nSimple: Time step for FSM state evaluation.",
    "noise_std_inlet": "Rigorous: Standard deviation of Gaussian white noise applied to inlet.\n\nSimple: Inlet random noise intensity.",
    "noise_std_outlet": "Rigorous: Standard deviation of Gaussian white noise applied to outlet.\n\nSimple: Outlet random noise intensity.",
    "noise_sigma_inlet": "Rigorous: 1D Gaussian filter smoothing width for inlet noise.\n\nSimple: Inlet noise smoothing factor.",
    "noise_sigma_outlet": "Rigorous: 1D Gaussian filter smoothing width for outlet noise.\n\nSimple: Outlet noise smoothing factor.",
    # ML Prep
    "history_length_minutes": "Rigorous: Historical lookback window length (minutes) for ML feature vector.\n\nSimple: Minutes of past data given to ML model.",
    "forecast_horizon_minutes": "Rigorous: Future forecast horizon length (minutes) for ML target labels.\n\nSimple: Minutes into the future the ML model predicts.",
    "stride_minutes": "Rigorous: Sliding window step size (minutes) between consecutive ML samples.\n\nSimple: Step size between training windows.",
    "ml_sampling_dt_seconds": "Rigorous: Uniform resampling interval (seconds) for ML window data.\n\nSimple: Time resolution of ML feature points.",
    # QA Firewall & Validation
    "finite_values": "Rigorous: Instantly rejects any simulation trajectory containing NaN or Inf values produced by numerical division-by-zero or step failure.\n\nSimple: Filters out crashed simulations with corrupted data.",
    "pressure_min_Pa": "Rigorous: Lower physical pressure boundary (Pa). Trajectories dropping below this limit are rejected to prevent unphysical gas expansion/vacuum.\n\nSimple: Minimum allowed pipeline pressure.",
    "pressure_max_Pa": "Rigorous: Upper physical pressure boundary (Pa). Trajectories exceeding this limit are rejected to enforce MAOP safety constraints.\n\nSimple: Maximum allowed pipeline pressure.",
    "flow_max_absolute_kg_s": "Rigorous: Absolute maximum flow rate magnitude (kg/s) to prevent choked flow or velocity explosion.\n\nSimple: Highest possible gas flow rate.",
    "temperature_min_K": "Rigorous: Minimum allowable thermodynamic gas temperature (Kelvin).\n\nSimple: Lowest allowed gas temperature.",
    "temperature_max_K": "Rigorous: Maximum allowable thermodynamic gas temperature (Kelvin).\n\nSimple: Highest allowed gas temperature.",
    "mass_conservation_max_error": "Rigorous: Maximum allowable percentage discrepancy between spatial linepack change and net integrated boundary mass flows.\n\nSimple: Tolerated error in overall mass accounting.",
    "max_pressure_drop_enabled": "Rigorous: Enforces a maximum allowable differential pressure drop across the pipeline length.\n\nSimple: Enable spatial pressure drop limit.",
    "max_drop_Pa": "Rigorous: Maximum allowable spatial pressure drop (Pa) between inlet and outlet.\n\nSimple: Maximum pressure difference between inlet and outlet.",
    "min_delivery_pressure_enabled": "Rigorous: Enforces a minimum contract/delivery pressure at the outlet node.\n\nSimple: Enable contractual minimum outlet delivery pressure.",
    "min_delivery_pressure_Pa": "Rigorous: Absolute minimum delivery pressure (Pa) required at the pipeline exit.\n\nSimple: Minimum pressure required at the delivery outlet.",
    "require_full_duration": "Rigorous: Rejects scenarios where the ODE integrator terminated early before reaching the full target end time (t_end).\n\nSimple: Ensure the simulation ran all the way to the end.",
    "flow_continuity_enabled": "Rigorous: Filters out unphysical instantaneous mass flow accelerations (dq/dt).\n\nSimple: Enable flow acceleration limit.",
    "max_dq_dt_kg_s2": "Rigorous: Maximum allowable flow acceleration (kg/s²).\n\nSimple: Maximum rate of flow change per second.",
    "numeric_instability_enabled": "Rigorous: Evaluates zero-crossing flips and Total Variation (TV) ratio strictly over the first 30 minutes of simulation to reject initial steady-state ringing.\n\nSimple: Filter out noisy numerical oscillations during initial warmup.",
    "max_flips_per_30_min": "Rigorous: Maximum allowed direction flips per 30-minute window for this variable.\n\nSimple: Maximum allowed direction wobbles in the first 30 minutes.",
    "max_tv_ratio": "Rigorous: Maximum allowed Total Variation to range ratio (TV/Range) in the first 30 minutes.\n\nSimple: Maximum allowed total roughness ratio in initial 30 min.",
}

# ---------------------------------------------------------
# LOAD & SAVE HELPERS
# ---------------------------------------------------------
def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

def save_yaml(path: Path, data: dict):
    with open(path, "w") as f:
        yaml.dump(data, f, sort_keys=False, default_flow_style=False)

def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)

def save_json(path: Path, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

# Initialize Session State
if "events_cfg" not in st.session_state:
    st.session_state.events_cfg = load_yaml(EVENTS_YAML)
if "env_cfg" not in st.session_state:
    st.session_state.env_cfg = load_yaml(ENV_YAML)
if "val_cfg" not in st.session_state:
    st.session_state.val_cfg = load_yaml(VAL_YAML)
if "win_cfg" not in st.session_state:
    st.session_state.win_cfg = load_yaml(WIN_YAML)
if "sim_cfg_raw" not in st.session_state:
    st.session_state.sim_cfg_raw = load_yaml(SIM_YAML)
if "sim_json" not in st.session_state:
    st.session_state.sim_json = load_json(SIM_JSON)

events_cfg = st.session_state.events_cfg
env_cfg = st.session_state.env_cfg
val_cfg = st.session_state.val_cfg
win_cfg = st.session_state.win_cfg
sim_cfg_raw = st.session_state.sim_cfg_raw
sim_json = st.session_state.sim_json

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

# ---------------------------------------------------------
# TABS NAVIGATION
# ---------------------------------------------------------
tab_names = [
    "Global & Solver",
    "Operating Envelope",
    "History Patterns",
    "Event Probabilities",
    "Event Families & FSM",
    "QA Firewall & Validation",
    "ML Prep & Windowing",
    "Static Specs (Read-Only)",
]

tabs = st.tabs(tab_names)

# ---------------------------------------------------------
# TAB 1: GLOBAL & SOLVER SETTINGS
# ---------------------------------------------------------
with tabs[0]:
    st.header("Global Simulation & Numerical Solver Settings")
    st.markdown("Configure runtime execution time, spatial grid, ODE solver tolerances, and capacitance parameters.")

    c1, c2, c3 = st.columns(3)
    with c1:
        t_end_sec = sim_json.get("t_end", 324000.0)
        t_end_hr = st.number_input(
            "Scenario Simulation Duration (hours)",
            min_value=1.0,
            max_value=1000.0,
            value=float(t_end_sec / 3600.0),
            step=1.0,
            help=HELP_DICT.get("simulation_length_hr", ""),
        )
        sim_json["t_end"] = t_end_hr * 3600.0

        n_nodes = st.number_input(
            "Spatial Grid Nodes (n_nodes)",
            min_value=10,
            max_value=500,
            value=int(sim_json.get("n_nodes", 80)),
            step=5,
            help=HELP_DICT.get("n_nodes", ""),
        )
        sim_json["n_nodes"] = n_nodes

    with c2:
        max_step = st.number_input(
            "ODE Solver Max Step (seconds)",
            min_value=0.1,
            max_value=300.0,
            value=float(sim_json.get("max_step", 14.0)),
            step=1.0,
            help=HELP_DICT.get("max_step", ""),
        )
        sim_json["max_step"] = max_step

        rtol = st.number_input(
            "ODE Relative Tolerance (rtol)",
            min_value=1e-8,
            max_value=1e-2,
            value=float(sim_json.get("rtol", 1e-5)),
            format="%.1e",
            help=HELP_DICT.get("rtol", ""),
        )
        sim_json["rtol"] = rtol

        atol = st.number_input(
            "ODE Absolute Tolerance (atol)",
            min_value=1e-8,
            max_value=1e-2,
            value=float(sim_json.get("atol", 1e-5)),
            format="%.1e",
            help=HELP_DICT.get("atol", ""),
        )
        sim_json["atol"] = atol

    with c3:
        kc_mult = st.number_input(
            "Capacitance Multiplier (kc_multiplier)",
            min_value=0.1,
            max_value=10.0,
            value=float(sim_json.get("kc_multiplier", 1.0)),
            step=0.05,
            help=HELP_DICT.get("kc_multiplier", ""),
        )
        sim_json["kc_multiplier"] = kc_mult

        class_a_ratio = st.slider(
            "Class A Scenario Ratio (Clean Baseline)",
            0.0,
            1.0,
            value=float(sim_cfg_raw.get("class_a_ratio", 0.0)),
            step=0.05,
            help=HELP_DICT.get("class_a_ratio", ""),
        )
        sim_cfg_raw["class_a_ratio"] = class_a_ratio

        save_full = st.checkbox(
            "Save Full 2D Spatial State Matrices",
            value=bool(sim_cfg_raw.get("save_full_state", False)),
            help=HELP_DICT.get("save_full_state", ""),
        )
        sim_cfg_raw["save_full_state"] = save_full

    st.markdown("---")
    st.subheader("Steady-Hold Warmup Settings")
    steady_hold = sim_cfg_raw.get("steady_hold", {})
    hold_dur = st.number_input(
        "Warmup Duration (minutes)",
        min_value=5.0,
        max_value=180.0,
        value=float(steady_hold.get("duration_minutes", 30.0)),
        step=5.0,
    )
    steady_hold["duration_minutes"] = hold_dur
    sim_cfg_raw["steady_hold"] = steady_hold

    # ---------------------------------------------------------
    # PARAMETER SWEEP CONFIGURATION
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("Parameter Sweep Configuration")
    st.markdown(
        "Configure the discrete grid values for simulation physics parameters. "
        "Each scenario will randomly sample one value from each list during generation."
    )

    sweep_raw = sim_cfg_raw.get("parameter_sweep", {})

    sweep_col1, sweep_col2, sweep_col3 = st.columns(3)

    with sweep_col1:
        r_min, r_max = st.slider(
            "Roughness Multiplier Bounds",
            0.5, 2.0,
            value=(
                float(sweep_raw.get("roughness_multiplier", {}).get("min", 1.0)),
                float(sweep_raw.get("roughness_multiplier", {}).get("max", 1.0))
            ),
            step=0.05,
        )
        sweep_raw["roughness_multiplier"] = {"nominal": 1.0, "min": r_min, "max": r_max}

    with sweep_col2:
        k_min, k_max = st.slider(
            "Kc Multiplier Bounds",
            0.5, 2.0,
            value=(
                float(sweep_raw.get("kc_multiplier", {}).get("min", 1.0)),
                float(sweep_raw.get("kc_multiplier", {}).get("max", 1.0))
            ),
            step=0.05,
        )
        sweep_raw["kc_multiplier"] = {"nominal": 1.0, "min": k_min, "max": k_max}

    with sweep_col3:
        i_min, i_max = st.slider(
            "Inlet Drift Bounds (kg/s)",
            0.0, 5.0,
            value=(
                float(sweep_raw.get("inlet_drift_kg_s", {}).get("min", 0.0)),
                float(sweep_raw.get("inlet_drift_kg_s", {}).get("max", 0.0))
            ),
            step=0.05,
        )
        sweep_raw["inlet_drift_kg_s"] = {"nominal": 0.0, "min": i_min, "max": i_max}

    sim_cfg_raw["parameter_sweep"] = sweep_raw

# ---------------------------------------------------------
# TAB 2: OPERATING ENVELOPE
# ---------------------------------------------------------
with tabs[1]:
    st.header("Pipeline Safe Operating Envelope")
    st.markdown("Configure physical operating boundaries (Pressures, Temperatures) for LHS sampling and event baseline mass flows.")

    envelope = env_cfg.get("envelope", {})

    for key, val in envelope.items():
        if isinstance(val, dict) and "nominal" in val:
            st.subheader(key)
            col_min, col_nom, col_max = st.columns(3)
            with col_min:
                val["min"] = st.number_input(
                    f"{key} Min",
                    value=float(val.get("min", 0.0)),
                    key=f"env_{key}_min",
                )
            with col_nom:
                val["nominal"] = st.number_input(
                    f"{key} Nominal",
                    value=float(val.get("nominal", 0.0)),
                    key=f"env_{key}_nom",
                )
            with col_max:
                val["max"] = st.number_input(
                    f"{key} Max",
                    value=float(val.get("max", 0.0)),
                    key=f"env_{key}_max",
                )
        elif isinstance(val, (int, float)):
            envelope[key] = st.number_input(
                f"{key}",
                value=float(val),
                key=f"env_{key}",
            )
    env_cfg["envelope"] = envelope

# ---------------------------------------------------------
# TAB 3: HISTORY PATTERNS
# ---------------------------------------------------------
with tabs[2]:
    st.header("Pre-Event History Patterns")
    st.markdown("Configure probability distribution for historical drift & warmup patterns.")

    patterns = events_cfg.get("history", {}).get("patterns", {})
    pat_keys = [f"pat_{k}" for k in patterns.keys()]
    for k, v in patterns.items():
        if f"pat_{k}" not in st.session_state:
            st.session_state[f"pat_{k}"] = float(v)

    cols_pat = st.columns(3)
    new_patterns = {}
    for i, pat in enumerate(patterns.keys()):
        key = f"pat_{pat}"
        with cols_pat[i % 3]:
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
    events_cfg["history"]["patterns"] = new_patterns

    st.subheader("Pre-Event History Durations (minutes)")
    dur_list = events_cfg.get("history", {}).get("duration_minutes", [30, 60, 120])
    dur_str = st.text_input(
        "Available History Durations (comma-separated minutes)",
        value=", ".join(map(str, dur_list)),
        help=HELP_DICT.get("history_durations", ""),
    )
    try:
        events_cfg["history"]["duration_minutes"] = [
            int(x.strip()) for x in dur_str.split(",") if x.strip()
        ]
    except Exception:
        st.error("Invalid format. Use comma-separated integers.")

# ---------------------------------------------------------
# TAB 4: EVENT PROBABILITIES
# ---------------------------------------------------------
with tabs[3]:
    st.header("Event Family Probability Weights")
    st.markdown("Configure relative weights for generating different operational anomaly families.")

    weights = events_cfg.get("events", {}).get("weights", {})
    wt_keys = [f"wt_{k}" for k in weights.keys()]
    for k, v in weights.items():
        if f"wt_{k}" not in st.session_state:
            st.session_state[f"wt_{k}"] = float(v)

    cols_wt = st.columns(3)
    new_weights = {}
    for i, fam in enumerate(weights.keys()):
        key = f"wt_{fam}"
        with cols_wt[i % 3]:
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
    events_cfg["events"]["weights"] = new_weights

    st.subheader("Event Ramp Durations (minutes)")
    ramp_list = events_cfg.get("events", {}).get("ramp_minutes", [5, 10, 15, 30])
    ramp_str = st.text_input(
        "Available Event Ramp Durations (comma-separated minutes)",
        value=", ".join(map(str, ramp_list)),
        help=HELP_DICT.get("ramp_durations", ""),
    )
    try:
        events_cfg["events"]["ramp_minutes"] = [
            int(x.strip()) for x in ramp_str.split(",") if x.strip()
        ]
    except Exception:
        st.error("Invalid format. Use comma-separated integers.")

# ---------------------------------------------------------
# TAB 5: EVENT FAMILIES & FSM PARAMETERS
# ---------------------------------------------------------
with tabs[4]:
    st.header("Event Family Parameters & Continuous FSM Configuration")
    event_families = list(events_cfg.get("events", {}).get("parameters", {}).keys())

    sub_tabs = st.tabs(event_families)
    rng = np.random.default_rng()

    for idx, family in enumerate(event_families):
        with sub_tabs[idx]:
            st.subheader(f"Family: {family}")
            params = events_cfg.get("events", {}).get("parameters", {}).get(family, {})

            if family == "fsm_continuous":
                st.markdown("#### FSM Markov Chain Parameters")
                if "noise_std_inlet" not in params: params["noise_std_inlet"] = 0.5
                if "noise_std_outlet" not in params: params["noise_std_outlet"] = 0.5
                if "noise_sigma_inlet" not in params: params["noise_sigma_inlet"] = 30.0
                if "noise_sigma_outlet" not in params: params["noise_sigma_outlet"] = 30.0

            new_params = {}
            cols_fam = st.columns(2)
            c_idx = 0

            for key, val in params.items():
                if isinstance(val, (int, float)):
                    with cols_fam[c_idx % 2]:
                        if "fraction" in key:
                            min_v, max_v, step = 0.0, 2.0, 0.01
                        elif "hr" in key or "minutes" in key or "dur" in key or "ramp" in key:
                            min_v, max_v, step = 0.0, 500.0, (0.1 if isinstance(val, float) else 1)
                        elif "sigma" in key:
                            min_v, max_v, step = 1.0, 120.0, 1.0
                        elif "noise" in key:
                            min_v, max_v, step = 0.0, 5.0, 0.1
                        else:
                            min_v, max_v, step = 0.0, (float(val) * 2.0 if val > 0 else 100.0), 0.1

                        if isinstance(val, int):
                            min_v, max_v, step = int(min_v), int(max_v), int(step) if int(step) > 0 else 1
                            new_params[key] = st.number_input(
                                f"{key}", value=val, min_value=min_v, max_value=max_v, step=step, key=f"{family}_{key}"
                            )
                        else:
                            min_v, max_v, step = float(min_v), float(max_v), float(step)
                            new_params[key] = st.number_input(
                                f"{key}", value=float(val), min_value=min_v, max_value=max_v, step=step, key=f"{family}_{key}"
                            )
                    c_idx += 1

                elif isinstance(val, list):
                    is_prob = key == "state_probs"
                    if is_prob:
                        st.markdown(f"**{key} (State Probabilities: Nominal, Draft, Cycle, Trip)**")
                        prob_keys = [f"prob_{family}_{key}_{j}" for j in range(len(val))]
                        for j, v in enumerate(val):
                            if prob_keys[j] not in st.session_state:
                                st.session_state[prob_keys[j]] = float(v)
                        
                        cols_p = st.columns(len(val))
                        new_p = []
                        state_names = ["Nominal", "Draft", "Cycle", "Trip"]
                        for j in range(len(val)):
                            pk = prob_keys[j]
                            lbl = state_names[j] if j < len(state_names) else f"State {j}"
                            with cols_p[j]:
                                st.slider(lbl, 0.0, 1.0, key=pk, on_change=normalize_group, args=(prob_keys, pk))
                                new_p.append(st.session_state[pk])
                        new_params[key] = new_p
                    else:
                        with cols_fam[c_idx % 2]:
                            val_str = ", ".join(map(str, val))
                            inp = st.text_input(f"{key} (comma-separated list)", val_str, key=f"{family}_{key}")
                            try:
                                new_params[key] = [float(x.strip()) if "." in x else int(x.strip()) for x in inp.split(",")]
                            except Exception:
                                new_params[key] = val
                        c_idx += 1
                else:
                    new_params[key] = val

            events_cfg["events"]["parameters"][family] = new_params

            # Preview Button
            st.markdown("---")
            if st.button(f"Generate Preview for {family}", key=f"btn_prev_{family}"):
                with st.spinner("Generating sample boundary flow profiles..."):
                    try:
                        baseline_flow = env_cfg["envelope"]["inlet_flow_kg_s"]["nominal"]
                        t_end_h = sim_json.get("t_end", 324000.0) / 3600.0
                        event_time_h = min(5.0, t_end_h * 0.1)

                        sim_cfg_obj = load_simulation_config(SIM_YAML)
                        event_def = generate_event(
                            rng=rng,
                            family=family,
                            baseline=baseline_flow,
                            envelope=sim_cfg_obj.envelope,
                            event_time_hr=event_time_h,
                            t_end_hr=t_end_h,
                            parameters=events_cfg["events"]["parameters"],
                        )
                        schedules = event_to_schedule(event_def, t_end_h)

                        if getattr(event_def, "event_type", None) == "fsm_continuous":
                            in_sched = schedules.get("inlet", schedules)
                            out_sched = schedules.get("outlet", schedules)
                        else:
                            is_in = "inlet" in family or "combined" in family
                            is_out = "outlet" in family or "combined" in family
                            flat_sched = {"times_hr": [0.0, t_end_h], "values": [baseline_flow, baseline_flow], "transition_time": [0.1, 0.1]}
                            in_sched = schedules if is_in else flat_sched
                            out_sched = schedules if is_out else flat_sched

                        inlet_func = make_absolute_bc(in_sched["times_hr"], in_sched["values"], in_sched.get("transition_time", 0.1))
                        outlet_func = make_absolute_bc(out_sched["times_hr"], out_sched["values"], out_sched.get("transition_time", 0.1))

                        t_eval = np.arange(0, t_end_h, 1.0 / 60.0)
                        in_vals = [inlet_func(t * 3600.0) for t in t_eval]
                        out_vals = [outlet_func(t * 3600.0) for t in t_eval]

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=t_eval, y=in_vals, mode="lines", name="INLET Flow (kg/s)", line=dict(color="deepskyblue", width=2)))
                        fig.add_trace(go.Scatter(x=t_eval, y=out_vals, mode="lines", name="OUTLET Flow (kg/s)", line=dict(color="#FF9800", width=2)))
                        fig.update_layout(
                            title=f"Sample Boundary Flow Schedule: {family}",
                            xaxis_title="Time (hours)",
                            yaxis_title="Mass Flow (kg/s)",
                            template="plotly_dark",
                            height=380,
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Failed to generate preview: {e}")

# ---------------------------------------------------------
# TAB 6: QA FIREWALL & VALIDATION
# ---------------------------------------------------------
with tabs[5]:
    st.header("Quality Assurance Firewall & Validation Thresholds")
    st.markdown("Configure physical rejection rules applied to simulated scenarios (`validation.yaml`).")

    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.subheader("Physical Absolute Limits")
        
        # Finite values
        fin_val = val_cfg.get("finite_values", {})
        fin_val["enabled"] = st.checkbox(
            "Reject NaN / Inf values",
            value=bool(fin_val.get("enabled", True)),
            help=HELP_DICT.get("finite_values", ""),
        )
        val_cfg["finite_values"] = fin_val

        # Pressure Bounds
        pb = val_cfg.get("pressure_bounds", {})
        pb["min_Pa"] = st.number_input(
            "Pressure Min (Pa)",
            value=float(pb.get("min_Pa", 1e6)),
            help=HELP_DICT.get("pressure_min_Pa", ""),
        )
        pb["max_Pa"] = st.number_input(
            "Pressure Max (Pa)",
            value=float(pb.get("max_Pa", 1e7)),
            help=HELP_DICT.get("pressure_max_Pa", ""),
        )
        val_cfg["pressure_bounds"] = pb

        # Flow Bounds
        fb = val_cfg.get("flow_bounds", {})
        fb["max_absolute_kg_s"] = st.number_input(
            "Flow Max Absolute (kg/s)",
            value=float(fb.get("max_absolute_kg_s", 500.0)),
            help=HELP_DICT.get("flow_max_absolute_kg_s", ""),
        )
        val_cfg["flow_bounds"] = fb

        # Temperature Bounds
        tb = val_cfg.get("temperature_bounds", {})
        tb["min_K"] = st.number_input(
            "Temperature Min (K)",
            value=float(tb.get("min_K", 200.0)),
            help=HELP_DICT.get("temperature_min_K", ""),
        )
        tb["max_K"] = st.number_input(
            "Temperature Max (K)",
            value=float(tb.get("max_K", 400.0)),
            help=HELP_DICT.get("temperature_max_K", ""),
        )
        val_cfg["temperature_bounds"] = tb

        # Mass Conservation
        mc = val_cfg.get("mass_conservation", {})
        mc["max_error_percent"] = st.number_input(
            "Mass Conservation Max Error (%)",
            value=float(mc.get("max_error_percent", 5.0)),
            help=HELP_DICT.get("mass_conservation_max_error", ""),
        )
        val_cfg["mass_conservation"] = mc

    with col_v2:
        st.subheader("Continuity & Delivery Limits")

        # Pressure Drop & Delivery Pressure
        mpd = val_cfg.get("max_pressure_drop", {})
        mpd["enabled"] = st.checkbox(
            "Max Pressure Drop Enabled",
            value=bool(mpd.get("enabled", True)),
            help=HELP_DICT.get("max_pressure_drop_enabled", ""),
        )
        mpd["max_drop_Pa"] = st.number_input(
            "Max Pressure Drop (Pa)",
            value=float(mpd.get("max_drop_Pa", 4e6)),
            help=HELP_DICT.get("max_drop_Pa", ""),
        )
        val_cfg["max_pressure_drop"] = mpd

        mdp = val_cfg.get("min_delivery_pressure", {})
        mdp["enabled"] = st.checkbox(
            "Min Delivery Pressure Enabled",
            value=bool(mdp.get("enabled", True)),
            help=HELP_DICT.get("min_delivery_pressure_enabled", ""),
        )
        mdp["min_Pa"] = st.number_input(
            "Min Delivery Pressure (Pa)",
            value=float(mdp.get("min_Pa", 3e6)),
            help=HELP_DICT.get("min_delivery_pressure_Pa", ""),
        )
        val_cfg["min_delivery_pressure"] = mdp

        # Full Duration
        fd = val_cfg.get("full_duration", {})
        fd["require_full_duration"] = st.checkbox(
            "Require Full Duration Target Completion",
            value=bool(fd.get("require_full_duration", True)),
            help=HELP_DICT.get("require_full_duration", ""),
        )
        val_cfg["full_duration"] = fd

        # Flow Continuity
        fc = val_cfg.get("flow_continuity", {})
        fc["enabled"] = st.checkbox(
            "Flow Continuity Enabled",
            value=bool(fc.get("enabled", True)),
            help=HELP_DICT.get("flow_continuity_enabled", ""),
        )
        fc["max_dq_dt_kg_s2"] = st.number_input(
            "Max dq/dt (kg/s²)",
            value=float(fc.get("max_dq_dt_kg_s2", 50.0)),
            help=HELP_DICT.get("max_dq_dt_kg_s2", ""),
        )
        val_cfg["flow_continuity"] = fc

    st.markdown("---")
    st.subheader("Numerical Instability Checks (First 30 Minutes Only)")
    ni = val_cfg.get("numeric_instability", {})
    ni["enabled"] = st.checkbox(
        "Enable Ringing & Total Variation Filtering",
        value=bool(ni.get("enabled", True)),
        help=HELP_DICT.get("numeric_instability_enabled", ""),
    )

    thresholds = ni.get("thresholds", {})
    cols_ni = st.columns(3)

    for i, col_name in enumerate(["INLET_P", "OUTLET_P", "INLET_Q", "OUTLET_Q", "LINEPACK"]):
        with cols_ni[i % 3]:
            st.markdown(f"**{col_name} Thresholds**")
            t_data = thresholds.get(col_name, {"max_flips_per_30_min": 10, "max_tv_ratio": 5.0})
            t_data["max_flips_per_30_min"] = st.number_input(
                f"{col_name} Max Flips / 30 min",
                value=float(t_data.get("max_flips_per_30_min", 10.0)),
                key=f"ni_flips_{col_name}",
                help=HELP_DICT.get("max_flips_per_30_min", ""),
            )
            t_data["max_tv_ratio"] = st.number_input(
                f"{col_name} Max TV Ratio",
                value=float(t_data.get("max_tv_ratio", 5.0)),
                key=f"ni_tv_{col_name}",
                help=HELP_DICT.get("max_tv_ratio", ""),
            )
            thresholds[col_name] = t_data

    ni["thresholds"] = thresholds
    val_cfg["numeric_instability"] = ni

# ---------------------------------------------------------
# TAB 7: ML PREP & WINDOWING
# ---------------------------------------------------------
with tabs[6]:
    st.header("Machine Learning Window Extraction & Dataset Splitting")
    st.markdown("Configure sliding window sizes (`windows.yaml`) and train/val/test split ratios.")

    win_data = win_cfg.get("windows", {})
    c_w1, c_w2 = st.columns(2)

    with c_w1:
        st.subheader("Window Slicing Parameters")
        win_data["history_length_minutes"] = st.number_input(
            "Lookback History Length (minutes)", value=float(win_data.get("history_length_minutes", 60.0)), step=5.0, help=HELP_DICT.get("history_length_minutes", "")
        )
        win_data["forecast_horizon_minutes"] = st.number_input(
            "Forecast Horizon Length (minutes)", value=float(win_data.get("forecast_horizon_minutes", 360.0)), step=15.0, help=HELP_DICT.get("forecast_horizon_minutes", "")
        )
        win_data["stride_minutes"] = st.number_input(
            "Window Sliding Stride (minutes)", value=float(win_data.get("stride_minutes", 15.0)), step=5.0, help=HELP_DICT.get("stride_minutes", "")
        )
        win_data["ml_sampling_dt_seconds"] = st.number_input(
            "Resampling dt (seconds)", value=float(win_data.get("ml_sampling_dt_seconds", 60.0)), step=10.0, help=HELP_DICT.get("ml_sampling_dt_seconds", "")
        )
        win_cfg["windows"] = win_data

    with c_w2:
        st.subheader("Dataset Splitting Ratios (Must sum to 1.0)")
        split_data = win_cfg.get("splitting", {"train": 0.70, "validation": 0.15, "test": 0.15})
        split_keys = ["split_train", "split_val", "split_test"]

        if "split_train" not in st.session_state: st.session_state.split_train = float(split_data.get("train", 0.70))
        if "split_val" not in st.session_state: st.session_state.split_val = float(split_data.get("validation", 0.15))
        if "split_test" not in st.session_state: st.session_state.split_test = float(split_data.get("test", 0.15))

        st.slider("Train Split Fraction", 0.0, 1.0, key="split_train", on_change=normalize_group, args=(split_keys, "split_train"))
        st.slider("Validation Split Fraction", 0.0, 1.0, key="split_val", on_change=normalize_group, args=(split_keys, "split_val"))
        st.slider("Test Split Fraction", 0.0, 1.0, key="split_test", on_change=normalize_group, args=(split_keys, "split_test"))

        split_data["train"] = st.session_state.split_train
        split_data["validation"] = st.session_state.split_val
        split_data["test"] = st.session_state.split_test
        win_cfg["splitting"] = split_data

# ---------------------------------------------------------
# TAB 8: STATIC SPECS (READ-ONLY)
# ---------------------------------------------------------
with tabs[7]:
    st.header("Pipeline Physical Specs & Fluid Parameters (Static)")
    st.info("These parameters define the fixed physical pipeline asset and gas composition. They remain static across simulation scenarios.")

    cs1, cs2 = st.columns(2)
    with cs1:
        st.markdown("### Pipeline Geometry")
        st.code(
            f"Length:           {sim_json.get('length', 450085.0):,.1f} meters (450 km)\n"
            f"Inner Diameter:   {sim_json.get('diameter', 1.2192)} meters (48 inches)\n"
            f"Roughness:        {sim_json.get('roughness', 7.47e-5)} meters\n"
            f"Elevation File:   {sim_json.get('elevation_file', 'data/elevation_profile.csv')}\n",
            language="text"
        )
    with cs2:
        st.markdown("### Fluid Thermodynamic Properties")
        st.code(
            f"Fluid Name:       {sim_json.get('fluid_name', 'Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct')}\n"
            f"PVT Table:        {sim_json.get('pvt_file', 'lookup_tables/*.npz')}\n"
            f"Primary Gas:      Methane (96.36% mol)\n"
            f"Inerts / Heavy:   Nitrogen (2.18%), Ethane (1.22%)\n",
            language="text"
        )

# ---------------------------------------------------------
# GLOBAL SAVE BUTTON
# ---------------------------------------------------------
st.markdown("---")
if st.button("Save All Configurations", type="primary", use_container_width=True):
    try:
        save_yaml(EVENTS_YAML, events_cfg)
        save_yaml(ENV_YAML, env_cfg)
        save_yaml(VAL_YAML, val_cfg)
        save_yaml(WIN_YAML, win_cfg)
        save_yaml(SIM_YAML, sim_cfg_raw)
        save_json(SIM_JSON, sim_json)

        st.cache_data.clear()
        st.success("Successfully updated all configuration files: events.yaml, envelope.yaml, validation.yaml, windows.yaml, simulation.yaml, simulation_config.json!")
    except Exception as e:
        st.error(f"Failed to save configurations: {e}")

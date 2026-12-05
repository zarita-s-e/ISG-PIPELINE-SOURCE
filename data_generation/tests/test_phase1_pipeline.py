"""Comprehensive Phase-1 pipeline tests for `data_generation.simulation.*`."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from data_generation.config import (
    OperatingEnvelope,
    ParameterSweepConfig,
    SimulationConfig,
    VariableBounds,
    load_simulation_config,
)
from data_generation.simulation.distributions import (
    _get_steady_state_flow_bounds,
    generate_grid_sweep_operating_points,
    generate_lhs_operating_points,
    sample_near_boundary,
    sample_operating_point,
    sample_variable,
)
from data_generation.simulation.events import (
    EventDefinition,
    _generate_fsm_flows,
    _generate_operational_noise,
    event_to_schedule,
    generate_event,
    s_curve_ramp,
)
from data_generation.simulation.history import generate_history
from data_generation.simulation.manifest import ManifestManager, compute_config_hash
from data_generation.simulation.parallel import _worker_run
from data_generation.simulation.runner import (
    SimulationResult,
    build_boundary_conditions,
    make_absolute_bc,
    run_single_scenario,
)
from data_generation.simulation.scenario import Scenario
from data_generation.simulation.serialization import save_metadata, save_trajectory
from data_generation.simulation.validation import ValidationResult, validate_result
from engine.data_structures import (
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
)
from engine.friction import create_friction_factor_function
from engine.simulation import (
    create_property_functions_from_npz,
    load_elevation_profile,
)
from engine.steady_state import solve_steady_state

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_YAML_PATH = REPO_ROOT / "data_generation" / "configs" / "simulation.yaml"
LIVE_SIM_JSON_PATH = REPO_ROOT / "configs" / "simulation_config.json"

ALL_HISTORY_PATTERNS = [
    "stable",
    "slow_drift",
    "ramp",
    "oscillation",
    "multiple_disturbances",
    "recovery_before_event",
    "near_boundary",
]

ALL_EVENT_FAMILIES = [
    "inlet_shutdown",
    "inlet_reduction",
    "inlet_recovery",
    "outlet_withdrawal_change",
    "combined_disturbance",
    "maintenance_intervention",
    "no_event_control",
    "fsm_continuous",
]

MANIFEST_24_COLUMNS = [
    "scenario_id",
    "seed",
    "scenario_family",
    "history_pattern",
    "generator_version",
    "simulator_version",
    "config_hash",
    "event_time",
    "simulation_end",
    "history_duration",
    "forecast_horizon",
    "status",
    "validation_status",
    "reason",
    "output_path",
    "generation_time_s",
    "timestamp",
    "hostname",
    "worker_pid",
    "initial_conditions_json",
    "pre_event_schedule_json",
    "event_schedule_json",
    "post_event_schedule_json",
    "scenario_metadata_json",
]

BASE_11_TRAJECTORY_COLUMNS = [
    "time_s",
    "inlet_pressure_Pa",
    "inlet_flow_kg_s",
    "inlet_temperature_K",
    "outlet_pressure_Pa",
    "outlet_flow_kg_s",
    "outlet_temperature_K",
    "linepack_kg",
    "roughness_multiplier",
    "kc_multiplier",
    "inlet_drift_kg_s",
]


@pytest.fixture(scope="module")
def base_config() -> SimulationConfig:
    return load_simulation_config(SIM_YAML_PATH)


@pytest.fixture(scope="module")
def solved_short_scenario_and_config(
    base_config: SimulationConfig,
) -> tuple[Scenario, SimulationConfig]:
    """Build a physically solved 21-node, 600-second Scenario for fast real-engine runs."""
    cfg = copy.deepcopy(base_config)
    cfg.simulator.n_nodes = 21
    cfg.simulator.t_end = 600.0
    cfg.simulator.max_step = 30.0
    cfg.steady_hold.duration_minutes = 3.0

    # Solve exact steady-state mass flow for clean t=0 equilibrium
    pipe = PipelineConfig(
        length=cfg.simulator.length,
        diameter=cfg.simulator.diameter,
        roughness=cfg.simulator.roughness,
        n_nodes=cfg.simulator.n_nodes,
        elevation_change=0.0,
    )
    data_files = DataFilesConfig(
        pvt_lookup_file=cfg.simulator.pvt_file,
        elevation_file=cfg.simulator.elevation_file,
    )
    pipe.dz_array = load_elevation_profile(data_files, pipe)
    fluid = FluidConfig(name=cfg.simulator.fluid_name, viscosity=None)
    rho_func, _, visc_func = create_property_functions_from_npz(data_files, fluid)
    fluid.viscosity_func = visc_func
    friction_func = create_friction_factor_function(
        pipe, fluid, rho_func, verbose=False, roughness_multiplier=0.8
    )

    op = OperatingConditions(
        mass_flow=110.0,
        p_inlet=7_000_000.0,
        p_outlet=6_400_000.0,
        T_inlet=319.15,
        T_outlet=291.01,
        outlet_trip_pressure=41.01325e5,
    )
    solve_steady_state(pipe, fluid, op, rho_func, friction_func, fixed_mass_flow=False)
    m0 = float(op.mass_flow)

    hold_hr = 3.0 / 60.0  # 180 s steady hold
    end_hr = 600.0 / 3600.0  # 600 s total
    ramp_hr = 2.0 / 60.0  # 120 s gentle inlet ramp
    target_flow = max(cfg.envelope.inlet_flow_kg_s.min, m0 * 0.90)

    pre_sched = {
        "times_hr": [0.0, hold_hr],
        "values": [m0, m0],
        "transition_time": [0.0, 0.0],
    }
    ev_sched = {
        "times_hr": [hold_hr, hold_hr + ramp_hr, end_hr],
        "values": [m0, target_flow, target_flow],
        "transition_time": [0.0, ramp_hr, 0.0],
    }

    scenario = Scenario(
        scenario_id="S000000",
        seed=42,
        scenario_family="inlet_reduction",
        history_pattern="stable",
        initial_conditions={
            "mass_flow": m0,
            "p_inlet": 7_000_000.0,
            "p_outlet": 6_400_000.0,
            "T_inlet": 319.15,
            "T_outlet": 291.01,
        },
        pre_event_schedule=pre_sched,
        event_schedule=ev_sched,
        post_event_schedule=ev_sched,
        simulation_start=0.0,
        event_time=180.0,
        simulation_end=600.0,
        scenario_class="A",
        steady_hold_duration=180.0,
        dynamic_history_duration=0.0,
        total_pre_incident_duration=180.0,
        metadata={"source": "unit_test"},
        roughness_multiplier=0.8,
        kc_multiplier=1.0,
        inlet_drift_kg_s=0.5,
    )
    return scenario, cfg


# ==============================================================================
# 1. `distributions.py` — Sampling, Bounds Intersection, LHS & Grid Sweep
# ==============================================================================


def test_sample_variable_and_near_boundary_modes():
    rng = np.random.default_rng(101)

    # Constant / degenerate bounds (min == max) returns nominal
    const_bounds = VariableBounds(nominal=42.5, min=42.5, max=42.5)
    assert sample_variable(rng, const_bounds) == pytest.approx(42.5)
    assert sample_near_boundary(rng, const_bounds, boundary="min") == pytest.approx(
        42.5
    )

    # Uniform sampling strictly stays within [min, max] and spans range
    u_bounds = VariableBounds(nominal=50.0, min=10.0, max=90.0)
    draws = [sample_variable(rng, u_bounds) for _ in range(200)]
    assert min(draws) >= 10.0
    assert max(draws) <= 90.0
    assert max(draws) - min(draws) > 50.0

    # Near-boundary sampling clips to bottom / top density_factor window
    low_draws = [
        sample_near_boundary(rng, u_bounds, boundary="min", density_factor=0.1)
        for _ in range(50)
    ]
    assert all(10.0 <= v <= 18.0 for v in low_draws)

    high_draws = [
        sample_near_boundary(rng, u_bounds, boundary="max", density_factor=0.1)
        for _ in range(50)
    ]
    assert all(82.0 <= v <= 90.0 for v in high_draws)

    with pytest.raises(ValueError, match="Unknown boundary type"):
        sample_near_boundary(rng, u_bounds, boundary="center")


def test_steady_state_flow_intersection_and_disjoint_error(
    base_config: SimulationConfig,
):
    inter = _get_steady_state_flow_bounds(base_config.envelope)
    # [20, 140] intersect [105, 119] == [105, 119]
    assert inter.min == pytest.approx(105.0)
    assert inter.max == pytest.approx(119.0)

    # Operating point draws flow from intersection
    pt1 = sample_operating_point(np.random.default_rng(7), base_config.envelope)
    pt2 = sample_operating_point(np.random.default_rng(7), base_config.envelope)
    assert pt1 == pt2
    assert 105.0 <= pt1["mass_flow"] <= 119.0

    # Disjoint inlet/outlet bounds raise ValueError
    bad_env = copy.deepcopy(base_config.envelope)
    bad_env.inlet_flow_kg_s = VariableBounds(nominal=30.0, min=10.0, max=40.0)
    bad_env.outlet_flow_kg_s = VariableBounds(nominal=80.0, min=60.0, max=100.0)
    with pytest.raises(ValueError, match="do not intersect"):
        _get_steady_state_flow_bounds(bad_env)


def test_lhs_reproducibility_stratification_and_grid_sweep(
    base_config: SimulationConfig,
):
    sweep = base_config.parameter_sweep
    n = 16
    pts_a = generate_lhs_operating_points(n, base_config.envelope, sweep, seed=2026)
    pts_b = generate_lhs_operating_points(n, base_config.envelope, sweep, seed=2026)
    pts_c = generate_lhs_operating_points(n, base_config.envelope, sweep, seed=9999)

    assert pts_a == pts_b
    assert pts_a != pts_c
    assert len(pts_a) == n

    # Verify Latin Hypercube 1-per-stratum stratification across all 7 dimensions
    dim_bounds = [
        ("p_inlet", base_config.envelope.inlet_pressure_Pa),
        ("p_outlet", base_config.envelope.outlet_pressure_Pa),
        ("T_inlet", base_config.envelope.inlet_temperature_K),
        ("T_outlet", base_config.envelope.outlet_temperature_K),
        ("roughness_multiplier", sweep.roughness_multiplier),
        ("kc_multiplier", sweep.kc_multiplier),
        ("inlet_drift_kg_s", sweep.inlet_drift_kg_s),
    ]
    for key, b in dim_bounds:
        vals = np.array([p[key] for p in pts_a])
        assert np.all((vals >= b.min) & (vals <= b.max))
        strata = np.floor((vals - b.min) / (b.max - b.min) * n).astype(int)
        strata = np.clip(strata, 0, n - 1)
        assert set(strata.tolist()) == set(range(n))

    # Degenerate default ParameterSweepConfig (min == max) raises ValueError in qmc.scale
    with pytest.raises(ValueError):
        generate_lhs_operating_points(
            4, base_config.envelope, ParameterSweepConfig(), seed=1
        )

    # Grid sweep collapses constant dimensions to [nominal]
    env_const_t = copy.deepcopy(base_config.envelope)
    env_const_t.inlet_temperature_K = VariableBounds(319.15, 319.15, 319.15)
    env_const_t.outlet_temperature_K = VariableBounds(291.01, 291.01, 291.01)
    grid = generate_grid_sweep_operating_points(env_const_t, points_per_dim=2)
    assert len(grid) == 2**3  # 3 varying dims (flow, p_in, p_out), 2 constant dims


# ==============================================================================
# 2. `history.py` — All 7 Pre-Event History Patterns & Edge Cases
# ==============================================================================


@pytest.mark.parametrize("pattern", ALL_HISTORY_PATTERNS + ["fsm_continuous"])
def test_generate_history_all_patterns(pattern: str):
    rng = np.random.default_rng(42)
    bounds = VariableBounds(nominal=114.0, min=105.0, max=119.0)
    steady_hr = 0.5
    dyn_hr = 2.0
    baseline = 112.0

    times, values, transitions = generate_history(
        rng=rng,
        pattern=pattern,
        dynamic_duration_hr=dyn_hr,
        steady_hold_duration_hr=steady_hr,
        baseline=baseline,
        envelope_bounds=bounds,
    )

    assert len(times) == len(values) == len(transitions)
    assert len(times) >= 3

    t_arr = np.asarray(times, dtype=float)
    v_arr = np.asarray(values, dtype=float)
    tr_arr = np.asarray(transitions, dtype=float)

    assert np.isfinite(t_arr).all()
    assert np.isfinite(v_arr).all()
    assert np.isfinite(tr_arr).all()

    # Chronological monotonicity and boundary anchors
    assert t_arr[0] == pytest.approx(0.0)
    assert t_arr[1] == pytest.approx(steady_hr)
    assert t_arr[-1] == pytest.approx(steady_hr + dyn_hr)
    assert np.all(np.diff(t_arr) >= 0.0)
    assert np.all(tr_arr >= 0.0)

    # Mandatory flat hold at start + exact baseline join at event_time
    assert v_arr[0] == pytest.approx(baseline)
    assert v_arr[1] == pytest.approx(baseline)
    assert v_arr[-1] == pytest.approx(baseline)
    assert np.all((v_arr >= bounds.min) & (v_arr <= bounds.max))


def test_generate_history_zero_short_and_unknown_pattern():
    rng = np.random.default_rng(7)
    bounds = VariableBounds(nominal=114.0, min=105.0, max=119.0)

    # Zero dynamic duration -> pure 2-point steady hold
    t0, v0, tr0 = generate_history(rng, "slow_drift", 0.0, 0.5, 114.0, bounds)
    assert t0 == [0.0, 0.5]
    assert v0 == [114.0, 114.0]
    assert tr0 == [0.0, 0.0]

    # Very short dynamic duration (< 0.5 hr) falls back safely to stable
    ts, vs, trs = generate_history(
        rng, "multiple_disturbances", 0.25, 0.5, 114.0, bounds
    )
    assert len(ts) == len(vs) == len(trs) >= 2
    assert ts[0] == 0.0 and ts[1] == pytest.approx(0.5)
    assert all(v == pytest.approx(114.0) for v in vs)

    with pytest.raises(ValueError, match="Unknown history pattern"):
        generate_history(rng, "nonexistent_pattern", 2.0, 0.5, 114.0, bounds)


# ==============================================================================
# 3. `events.py` — All 8 Event Families + 4-State Stochastic Operator FSM
# ==============================================================================


@pytest.mark.parametrize("family", ALL_EVENT_FAMILIES)
def test_generate_event_and_schedule_all_8_families(
    family: str, base_config: SimulationConfig
):
    rng = np.random.default_rng(1234)
    baseline = 112.0
    event_time_hr = 2.0
    t_end_hr = 12.0

    ev = generate_event(
        rng=rng,
        family=family,
        baseline=baseline,
        envelope=base_config.envelope,
        event_time_hr=event_time_hr,
        t_end_hr=t_end_hr,
        parameters=base_config.events.parameters,
    )
    assert isinstance(ev, EventDefinition)
    assert ev.event_time_hr == pytest.approx(event_time_hr)
    assert ev.initial_value == pytest.approx(baseline)
    assert np.isfinite(ev.target_value)
    assert ev.ramp_duration_hr >= 0.0

    sched = event_to_schedule(ev, t_end_hr=t_end_hr)

    if family in {"inlet_shutdown", "fsm_continuous"}:
        assert sched.get("is_dual") is True
        for side in ("inlet", "outlet"):
            sub = sched[side]
            assert (
                len(sub["times_hr"])
                == len(sub["values"])
                == len(sub["transition_time"])
            )
            t_arr = np.asarray(sub["times_hr"], dtype=float)
            v_arr = np.asarray(sub["values"], dtype=float)
            assert t_arr[0] == pytest.approx(0.0)
            assert t_arr[-1] >= t_end_hr - 1e-6
            assert np.all(np.diff(t_arr) >= 0.0)
            assert np.isfinite(v_arr).all()
            # Verify continuous callable interpolation works across [0, t_end]
            bc_fn = make_absolute_bc(
                sub["times_hr"], sub["values"], sub["transition_time"]
            )
            probe_vals = [bc_fn(t) for t in np.linspace(0.0, t_end_hr * 3600.0, 25)]
            assert np.isfinite(probe_vals).all()
    else:
        assert (
            len(sched["times_hr"])
            == len(sched["values"])
            == len(sched["transition_time"])
        )
        t_arr = np.asarray(sched["times_hr"], dtype=float)
        v_arr = np.asarray(sched["values"], dtype=float)
        assert t_arr[0] == pytest.approx(event_time_hr)
        assert t_arr[-1] == pytest.approx(t_end_hr)
        assert np.all(np.diff(t_arr) >= 0.0)
        assert np.isfinite(v_arr).all()

        if family == "maintenance_intervention":
            assert ev.recovery_time_hr is not None
            assert ev.recovery_target == pytest.approx(baseline)
            assert len(sched["times_hr"]) == 5
        elif family == "no_event_control":
            assert ev.event_type == "none"
            assert ev.target_value == pytest.approx(baseline)
            assert all(v == pytest.approx(baseline) for v in sched["values"])


def test_outlet_withdrawal_high_vs_low_baseline_and_unknown_family(
    base_config: SimulationConfig,
):
    rng = np.random.default_rng(55)
    # Outlet envelope is [105, 119], midpoint = 112.0
    ev_high = generate_event(
        rng, "outlet_withdrawal_change", 116.0, base_config.envelope, 1.0, 6.0
    )
    assert ev_high.event_type == "outlet_flow"
    assert ev_high.target_value <= 116.0

    ev_low = generate_event(
        rng, "outlet_withdrawal_change", 107.0, base_config.envelope, 1.0, 6.0
    )
    assert ev_low.event_type == "outlet_flow"
    assert ev_low.target_value >= 107.0

    with pytest.raises(ValueError, match="Unknown event family"):
        generate_event(rng, "burst_pipe", 112.0, base_config.envelope, 1.0, 6.0)


@pytest.mark.parametrize(
    "state_probs,expected_recorded_state",
    [
        ([1.0, 0.0, 0.0, 0.0], "NOMINAL"),
        ([0.0, 1.0, 0.0, 0.0], "SUSTAINED_DRAFT"),
        ([0.0, 0.0, 1.0, 0.0], "VOLATILE_CYCLE_HALF"),
        ([0.0, 0.0, 0.0, 1.0], "TRIP"),
    ],
)
def test_fsm_4_states_and_metadata(
    state_probs: list[float],
    expected_recorded_state: str,
    base_config: SimulationConfig,
):
    rng = np.random.default_rng(99)
    params = dict(base_config.events.parameters["fsm_continuous"])
    params["state_probs"] = state_probs

    flows_in, flows_out, meta = _generate_fsm_flows(
        rng=rng,
        current_inlet=114.0,
        current_outlet=114.0,
        duration_hr=6.0,
        dt_min=1.0,
        params=params,
        env_inlet=base_config.envelope.inlet_flow_kg_s,
        env_outlet=base_config.envelope.outlet_flow_kg_s,
    )

    assert len(flows_in) == 360
    assert len(flows_out) == 360
    assert np.isfinite(flows_in).all()
    assert np.isfinite(flows_out).all()
    assert np.all(
        (flows_in >= base_config.envelope.inlet_flow_kg_s.min)
        & (flows_in <= base_config.envelope.inlet_flow_kg_s.max)
    )
    assert np.all(
        (flows_out >= base_config.envelope.outlet_flow_kg_s.min)
        & (flows_out <= base_config.envelope.outlet_flow_kg_s.max)
    )
    seq = meta["fsm_state_sequence"]
    assert len(seq) >= 1
    assert all(item["state"] == expected_recorded_state for item in seq)


def test_fsm_multi_state_transitions_and_helpers(base_config: SimulationConfig):
    # S-curve ramp & operational noise edge cases
    assert len(s_curve_ramp(100.0, 80.0, duration_mins=0.0, dt_min=1.0)) == 0
    ramp = s_curve_ramp(100.0, 80.0, duration_mins=10.0, dt_min=1.0)
    assert len(ramp) == 10
    assert ramp[0] > ramp[-1]

    rng = np.random.default_rng(321)
    assert len(_generate_operational_noise(rng, 0, 1.0)) == 0
    noise = _generate_operational_noise(rng, 200, std_dev=2.0, sigma=10.0)
    assert len(noise) == 200 and np.isfinite(noise).all()

    # Multi-state 24h trajectory visits multiple distinct FSM states
    params = dict(base_config.events.parameters["fsm_continuous"])
    params["state_probs"] = [0.25, 0.25, 0.25, 0.25]
    flows_in, flows_out, meta = _generate_fsm_flows(
        rng=rng,
        current_inlet=114.0,
        current_outlet=114.0,
        duration_hr=36.0,
        dt_min=1.0,
        params=params,
        env_inlet=base_config.envelope.inlet_flow_kg_s,
        env_outlet=base_config.envelope.outlet_flow_kg_s,
    )
    visited = {entry["state"] for entry in meta["fsm_state_sequence"]}
    assert len(visited) >= 2
    assert len(flows_in) == 2160 and len(flows_out) == 2160


# ==============================================================================
# 4. `scenario.py`, `runner.py`, `serialization.py`, `manifest.py`, `validation.py`
# ==============================================================================


def test_scenario_dict_roundtrip_and_make_absolute_bc(
    solved_short_scenario_and_config: tuple[Scenario, SimulationConfig],
    base_config: SimulationConfig,
):
    scenario, _ = solved_short_scenario_and_config
    payload = scenario.to_dict()
    payload["legacy_unused_field"] = "ignored"
    restored = Scenario.from_dict(payload)
    assert restored.to_dict() == scenario.to_dict()

    # Empty schedule fallback
    fn_empty = make_absolute_bc([], [77.0], [])
    assert fn_empty(100.0) == pytest.approx(77.0)

    # Logistic S-curve midpoint symmetry: [0h -> 100, 1h + 1h ramp -> 50]
    fn = make_absolute_bc([0.0, 1.0], [100.0, 50.0], [0.0, 1.0])
    assert fn(0.0) == pytest.approx(100.0)
    assert fn(3600.0) == pytest.approx(100.0)
    assert fn(5400.0) == pytest.approx(75.0, abs=1e-6)  # Exact midpoint of [3600, 7200]
    assert fn(7200.0) == pytest.approx(50.0)
    assert fn(99999.0) == pytest.approx(50.0)

    # Boundary condition builder produces callable flow & isothermal temperature functions
    bc = build_boundary_conditions(scenario, base_config)
    assert bc.Tinlet_func(123.0) == pytest.approx(
        scenario.initial_conditions["T_inlet"]
    )
    assert bc.Toutlet_func(123.0) == pytest.approx(
        scenario.initial_conditions["T_outlet"]
    )


def test_run_single_scenario_boundary_and_full_state_parquet_modes(
    tmp_path: Path,
    solved_short_scenario_and_config: tuple[Scenario, SimulationConfig],
):
    sim_json_hash_before = hashlib.sha256(LIVE_SIM_JSON_PATH.read_bytes()).hexdigest()
    base_scenario, base_cfg = solved_short_scenario_and_config

    # --- Mode 1: Boundary-only (save_full_state=False -> 11 columns) ---
    sc_bound = copy.deepcopy(base_scenario)
    cfg_bound = copy.deepcopy(base_cfg)
    cfg_bound.save_full_state = False

    res_bound = run_single_scenario(sc_bound, cfg_bound)
    assert res_bound.status == "SUCCESS", res_bound.reason
    assert res_bound.full_pressures is None
    assert res_bound.full_mass_flows is None

    val_bound = validate_result(res_bound, sc_bound, cfg_bound)
    assert val_bound.status == "ACCEPTED", val_bound.reason
    assert all(val_bound.checks.values())

    bound_pq = tmp_path / "boundary_only" / "S000000.parquet"
    save_trajectory(res_bound, sc_bound, bound_pq)
    df_bound = pd.read_parquet(bound_pq)
    assert list(df_bound.columns) == BASE_11_TRAJECTORY_COLUMNS
    assert len(df_bound) == len(res_bound.times)
    assert np.isfinite(df_bound.to_numpy()).all()

    # Verify custom Parquet schema header b"scenario" roundtrip
    schema = pq.read_schema(bound_pq)
    assert b"scenario" in schema.metadata
    header_sc = Scenario.from_dict(json.loads(schema.metadata[b"scenario"].decode()))
    assert header_sc.scenario_id == "S000000"
    assert header_sc.roughness_multiplier == pytest.approx(0.8)

    # --- Mode 2: Full spatial state (save_full_state=True -> 3*N + 10 = 73 columns for N=21) ---
    sc_full = copy.deepcopy(base_scenario)
    sc_full.scenario_id = "S000001"
    cfg_full = copy.deepcopy(base_cfg)
    cfg_full.save_full_state = True

    res_full = run_single_scenario(sc_full, cfg_full)
    assert res_full.status == "SUCCESS", res_full.reason
    assert res_full.full_pressures is not None
    assert res_full.full_mass_flows is not None
    assert res_full.full_temperatures is not None
    assert res_full.full_pressures.shape == (21, len(res_full.times))
    assert res_full.full_mass_flows.shape == (20, len(res_full.times))
    assert res_full.full_temperatures.shape == (21, len(res_full.times))

    full_pq = tmp_path / "full_state" / "S000001.parquet"
    save_trajectory(res_full, sc_full, full_pq)
    df_full = pd.read_parquet(full_pq)
    n_nodes = cfg_full.simulator.n_nodes
    assert df_full.shape[1] == 3 * n_nodes + 10  # 11 + 21 P_node + 20 F_seg + 21 T_node = 73
    assert "P_node_0" in df_full.columns and f"P_node_{n_nodes - 1}" in df_full.columns
    assert "F_seg_0" in df_full.columns and f"F_seg_{n_nodes - 2}" in df_full.columns
    assert "T_node_0" in df_full.columns and f"T_node_{n_nodes - 1}" in df_full.columns
    assert np.isfinite(df_full[[f"T_node_{i}" for i in range(n_nodes)]].to_numpy()).all()

    # Also test _worker_run and save_metadata into tmp_path
    save_metadata({"test_key": 123}, tmp_path / "worker_ds")
    assert (tmp_path / "worker_ds" / "metadata" / "generation_config.json").exists()

    w_sc, w_val, w_meta = _worker_run(
        (copy.deepcopy(base_scenario), cfg_bound, tmp_path / "worker_ds")
    )
    assert w_sc.scenario_id == "S000000"
    assert w_val.status == "ACCEPTED"
    assert "generation_time_s" in w_meta and "worker_pid" in w_meta
    assert (tmp_path / "worker_ds" / "trajectories" / "S000000.parquet").exists()

    assert (
        hashlib.sha256(LIVE_SIM_JSON_PATH.read_bytes()).hexdigest()
        == sim_json_hash_before
    )


def test_manifest_manager_24_col_roundtrip_and_statistics(
    tmp_path: Path,
    solved_short_scenario_and_config: tuple[Scenario, SimulationConfig],
):
    sc_acc, _ = solved_short_scenario_and_config
    sc_acc = copy.deepcopy(sc_acc)
    sc_rej = copy.deepcopy(sc_acc)
    sc_rej.scenario_id = "S000001"
    sc_rej.scenario_family = "inlet_shutdown"

    cfg_hash = compute_config_hash({"b": 2, "a": 1})
    assert cfg_hash == compute_config_hash({"a": 1, "b": 2})

    mgr = ManifestManager(
        tmp_path,
        generator_version="1.0.0",
        simulator_version="PipeTwin_1.0",
        config_hash=cfg_hash,
    )
    assert mgr.get_statistics() == {"total": 0}

    worker_meta = {
        "generation_time_s": 1.23,
        "timestamp": "2026-11-30T18:00:00",
        "hostname": "test-host",
        "worker_pid": 12345,
    }
    mgr.append(
        sc_acc,
        ValidationResult("ACCEPTED", "Passed all checks", {"finite_values": True}),
        str(tmp_path / "trajectories" / "S000000.parquet"),
        metadata=worker_meta,
    )
    mgr.append(
        sc_rej,
        ValidationResult("REJECTED", "Contains NaN or Inf values", {"finite_values": False}),
        str(tmp_path / "rejected" / "trajectories" / "S000001.parquet"),
        metadata=worker_meta,
    )
    mgr.flush()

    assert (tmp_path / "manifest.parquet").exists()

    # Reload in a brand-new ManifestManager instance to verify disk persistence
    reloaded = ManifestManager(tmp_path)
    df = reloaded._load()
    assert len(df) == 2
    assert set(df.columns) == set(MANIFEST_24_COLUMNS)
    assert df.shape[1] == 24
    assert reloaded.is_completed("S000000") is True
    assert reloaded.is_completed("S000001") is False

    stats = reloaded.get_statistics()
    assert stats["total"] == 2
    assert stats["accepted"] == 1
    assert stats["rejected"] == 1
    assert stats["acceptance_rate"] == pytest.approx(0.5)
    assert stats["by_family"] == {"inlet_reduction": 1}


def test_validate_result_catches_physical_and_numerical_failures(
    base_config: SimulationConfig,
):
    cfg = copy.deepcopy(base_config)
    cfg.validation.max_pressure_drop_enabled = True
    cfg.validation.min_delivery_pressure_enabled = True
    cfg.validation.full_duration_required = True

    ic = {
        "mass_flow": 110.0,
        "p_inlet": 6_800_000.0,
        "p_outlet": 6_200_000.0,
        "T_inlet": 319.15,
        "T_outlet": 291.01,
    }
    scenario = Scenario(
        scenario_id="S_VAL",
        seed=42,
        scenario_family="no_event_control",
        history_pattern="stable",
        initial_conditions=ic,
        pre_event_schedule={},
        event_schedule={},
        post_event_schedule={},
        simulation_start=0.0,
        event_time=1800.0,
        simulation_end=3600.0,
        steady_hold_duration=1800.0,
    )

    times = np.linspace(0.0, 3600.0, 61)  # 60s spacing
    clean_res = SimulationResult(
        status="SUCCESS",
        reason="",
        times=times,
        inlet_pressure=np.full_like(times, 6_800_000.0),
        inlet_flow=np.full_like(times, 110.0),
        inlet_temperature=np.full_like(times, 319.15),
        outlet_pressure=np.full_like(times, 6_200_000.0),
        outlet_flow=np.full_like(times, 110.0),
        outlet_temperature=np.full_like(times, 291.01),
        linepack=np.full_like(times, 28_000_000.0),
        mass_conservation_error=0.2,
        solver_metadata={},
    )

    # 0. Clean run is ACCEPTED
    val_ok = validate_result(clean_res, scenario, cfg)
    assert val_ok.status == "ACCEPTED", val_ok.reason
    assert all(val_ok.checks.values())

    # 1. Solver failure status
    failed_sim = SimulationResult(status="FAILED", reason="LSODA step size underflow")
    val_fail = validate_result(failed_sim, scenario, cfg)
    assert val_fail.status == "REJECTED"
    assert "Simulator failure" in val_fail.reason

    # 2. NaN / Inf values
    r_nan = copy.deepcopy(clean_res)
    r_nan.outlet_flow[10] = np.nan
    v = validate_result(r_nan, scenario, cfg)
    assert v.status == "REJECTED" and not bool(v.checks["finite_values"])

    # 3. Negative pressure (violates pressure_validity & min_delivery_pressure)
    r_neg_p = copy.deepcopy(clean_res)
    r_neg_p.outlet_pressure[20] = -50_000.0
    v = validate_result(r_neg_p, scenario, cfg)
    assert v.status == "REJECTED"
    assert not bool(v.checks["pressure_validity"])
    assert not bool(v.checks["min_delivery_pressure"])

    # 4. Mass conservation imbalance
    r_mass = copy.deepcopy(clean_res)
    r_mass.mass_conservation_error = cfg.validation.mass_conservation_max_error + 25.0
    v = validate_result(r_mass, scenario, cfg)
    assert v.status == "REJECTED" and not bool(v.checks["mass_conservation"])

    # 5. Step discontinuities (pressure dP/dt & flow dq/dt shockwaves)
    r_disc = copy.deepcopy(clean_res)
    r_disc.times = np.array([0.0, 0.5, 3600.0])
    r_disc.inlet_pressure = np.array([6.8e6, 9.5e6, 6.8e6])  # 5.4e6 Pa/s > 1e6 Pa/s
    r_disc.inlet_flow = np.array([110.0, 200.0, 110.0])  # 180 kg/s^2 > 50 kg/s^2
    r_disc.inlet_temperature = np.array([319.15, 330.0, 319.15])  # 21.7 K/s > 1 K/s
    r_disc.outlet_pressure = np.array([6.2e6, 6.2e6, 6.2e6])
    r_disc.outlet_flow = np.array([110.0, 110.0, 110.0])
    r_disc.outlet_temperature = np.array([291.01, 291.01, 291.01])
    r_disc.linepack = np.array([28e6, 28e6, 28e6])
    v = validate_result(r_disc, scenario, cfg)
    assert v.status == "REJECTED"
    assert not bool(v.checks["state_continuity_pressure"])
    assert not bool(v.checks["flow_continuity"])
    assert not bool(v.checks["temperature_continuity"])

    # 6. Steady-hold drift, truncated duration, boundary mismatch & linepack out of bounds
    r_misc = copy.deepcopy(clean_res)
    r_misc.times = np.linspace(0.0, 2400.0, 61)  # Ends 1200s early -> full_duration fails
    r_misc.inlet_flow[0] = 50.0  # Mismatches IC 110 kg/s -> boundary_consistency & steady_hold fail
    r_misc.linepack[:] = 1_000_000.0  # 1000 tonnes < 5000 tonnes -> linepack_bounds fails
    v = validate_result(r_misc, scenario, cfg)
    assert v.status == "REJECTED"
    assert not bool(v.checks["full_duration"])
    assert not bool(v.checks["boundary_consistency"])
    assert not bool(v.checks["steady_hold"])
    assert not bool(v.checks["linepack_bounds"])

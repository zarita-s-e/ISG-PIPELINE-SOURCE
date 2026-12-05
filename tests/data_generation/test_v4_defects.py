"""Mandatory Pre-Flight Defect Regression Tests T-01, T-02, T-03 (SPEC-DG-V4.1 §2 & §9.1).

Covers:
- T-01 (`test_fix01_maintenance_dispatch`): FIX-01 exhaustive match/case dispatch
  for `maintenance_intervention` (non-degenerate flow excitation >= 5.0 kg/s) and
  strict `ValueError` on unrecognized `event_type`.
- T-02 (`test_fix02_scurve_ramp_durations`): FIX-02 removal of 1.0 h ramp clamp;
  12.0 h ramp achieves 10% -> 90% rise time in [9.0, 11.5] h and continuous dm/dt.
- T-03 (`test_fix03_true_station_flows`): FIX-03 true endpoint boundary fluxes
  (`m_in_inst_kg_s != F_seg_kg_s[0]` during sharp inlet packing) and full 40-node
  `T_node_K`.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from data_generation.config import OperatingEnvelope, VariableBounds, load_simulation_config
from data_generation.events import build_scenario_boundaries
from data_generation.runner import run_scenario_v4
from data_generation.simulation.events import event_to_schedule, generate_event
from data_generation.simulation.runner import (
    build_boundary_conditions as legacy_build_bc,
    make_absolute_bc,
)
from data_generation.simulation.scenario import Scenario

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_SIM_YAML = REPO_ROOT / "data_generation" / "configs" / "simulation.yaml"


# ==============================================================================
# T-01: FIX-01 — Maintenance Intervention Dispatch & Exhaustive match/case
# ==============================================================================


def test_fix01_maintenance_dispatch():
    """Verify FIX-01 in both v4.1 runner/events and legacy simulation/runner.

    Quantitative criteria (SPEC-DG-V4.1 §9.1 T-01):
    - `maintenance_intervention` produces max |m_dot(t) - m_ss| >= 5.0 kg/s.
    - Unrecognized `event_type` / `scenario_family` raises `ValueError` (no silent fallback).
    """
    m_ss = 110.0
    spec = {
        "scenario_id": "T01_MAINT",
        "campaign_id": "test_defects",
        "event_type": "maintenance_intervention",
        "p_anchor_bar": 68.0,
        "m_ss_kg_s": m_ss,
        "alpha_eps": 1.0,
        "k_c": 1.0,
        "dT_season_K": 0.0,
        "alpha_T_diurnal": 1.0,
        "is_steady_prefix": True,
        "thermal_mode": "pchip_instant",
        "seed": 202601,
    }
    rec = run_scenario_v4(spec)
    assert rec.accepted, f"Maintenance scenario rejected: {rec.reason_code} ({rec.reason_detail})"

    max_dm_in = float(np.max(np.abs(rec.m_in_inst_kg_s - m_ss)))
    max_dm_out = float(np.max(np.abs(rec.m_out_inst_kg_s - m_ss)))
    max_dm = max(max_dm_in, max_dm_out)
    assert max_dm >= 5.0, f"Maintenance intervention collapsed to flat hold: max |dm| = {max_dm:.3f} kg/s"
    assert rec.max_abs_dm_post_prefix_kg_s >= 5.0

    # Unknown event_type MUST raise ValueError (never silently fall back to steady hold)
    bad_spec = dict(spec)
    bad_spec["event_type"] = "unrecognized_phantom_event"
    with pytest.raises(ValueError, match="Unrecognized event_type"):
        build_scenario_boundaries(bad_spec)
    with pytest.raises(ValueError, match="Unrecognized event_type"):
        run_scenario_v4(bad_spec)

    # Also verify legacy simulation/runner.py FIX-01 patch directly
    legacy_cfg = load_simulation_config(LEGACY_SIM_YAML)
    pre_sched = {"times_hr": [0.0, 2.0], "values": [110.0, 110.0], "transition_time": [0.0, 0.0]}
    ev_sched = {
        "times_hr": [2.0, 4.0, 8.0, 10.0, 24.0],
        "values": [110.0, 75.0, 75.0, 110.0, 110.0],
        "transition_time": [0.0, 2.0, 0.0, 2.0, 0.0],
    }
    maint_sc = Scenario(
        scenario_id="LEG_MAINT",
        seed=7,
        scenario_family="maintenance_intervention",
        history_pattern="stable",
        initial_conditions={
            "mass_flow": 110.0,
            "p_inlet": 7.0e6,
            "p_outlet": 6.5e6,
            "T_inlet": 319.15,
            "T_outlet": 291.01,
        },
        pre_event_schedule=pre_sched,
        event_schedule=ev_sched,
        post_event_schedule=ev_sched,
        simulation_start=0.0,
        event_time=7200.0,
        simulation_end=86400.0,
    )
    legacy_bc = legacy_build_bc(maint_sc, legacy_cfg)
    t_probe = np.linspace(0.0, 24.0 * 3600.0, 241)
    legacy_in = np.array([legacy_bc.inlet_flow_func(float(t)) for t in t_probe])
    assert float(np.max(np.abs(legacy_in - 110.0))) >= 25.0

    bad_legacy_sc = copy.deepcopy(maint_sc)
    bad_legacy_sc.scenario_family = "unknown_legacy_family"
    with pytest.raises(ValueError, match="Unrecognized scenario_family"):
        legacy_build_bc(bad_legacy_sc, legacy_cfg)


# ==============================================================================
# T-02: FIX-02 — Unclamped C^1/C^2 S-Curve Ramp Durations (12.0 h Ramp)
# ==============================================================================


def test_fix02_scurve_ramp_durations():
    """Verify FIX-02: 12.0 h ramp is NOT clamped to <= 1.0 h, achieves 10%->90% rise
    time in [9.0, 11.5] h, and has continuous dm/dt everywhere.
    """
    m_ss = 100.0
    delta_m = 25.0
    t_start_h = 50.0
    ramp_h = 12.0

    spec = {
        "scenario_id": "T02_RAMP12",
        "campaign_id": "test_defects",
        "event_type": "ramp_transition",
        "p_anchor_bar": 64.0,
        "m_ss_kg_s": m_ss,
        "alpha_eps": 1.0,
        "k_c": 1.0,
        "is_steady_prefix": True,
        "thermal_mode": "isothermal_const",
        "seed": 202602,
        "event_params": {
            "event_start_h": t_start_h,
            "ramp_duration_h": ramp_h,
            "delta_m_kg_s": delta_m,
            "single_ramp": True,
            "outlet_lag_h": 0.0,
        },
    }
    bundle = build_scenario_boundaries(spec)
    f_in = bundle.bc.inlet_flow_func

    # Evaluate on a dense 10-second grid across [48 h, 66 h]
    t_dense_h = np.linspace(48.0, 66.0, int(18.0 * 360) + 1)
    t_dense_s = t_dense_h * 3600.0
    vals = np.asarray(f_in(t_dense_s), dtype=np.float64)

    # Verify exact endpoints
    assert float(f_in(t_start_h * 3600.0)) == pytest.approx(m_ss, abs=1.0e-12)
    assert float(f_in((t_start_h + ramp_h) * 3600.0)) == pytest.approx(m_ss + delta_m, abs=1.0e-12)
    assert float(f_in((t_start_h + 0.5 * ramp_h) * 3600.0)) == pytest.approx(
        m_ss + 0.5 * delta_m, abs=1.0e-12
    )

    # Measure 10% -> 90% rise time
    frac = (vals - m_ss) / delta_m
    idx_10 = int(np.searchsorted(frac, 0.10))
    idx_90 = int(np.searchsorted(frac, 0.90))
    rise_10_90_h = float(t_dense_h[idx_90] - t_dense_h[idx_10])
    assert 9.0 <= rise_10_90_h <= 11.5, (
        f"12.0 h ramp 10%->90% rise time {rise_10_90_h:.3f} h outside [9.0, 11.5] h"
    )

    # Verify continuous dm/dt: finite difference matches analytic derivative and has zero jumps
    dt_s = float(t_dense_s[1] - t_dense_s[0])
    dm_dt_fd = np.gradient(vals, dt_s)
    dm_dt_an = np.asarray(f_in.derivative(t_dense_s), dtype=np.float64)
    np.testing.assert_allclose(dm_dt_fd, dm_dt_an, rtol=1.0e-3, atol=1.0e-6)

    # Derivative vanishes smoothly at start and end knots and has no step discontinuities
    assert abs(float(f_in.derivative(t_start_h * 3600.0))) < 1.0e-14
    assert abs(float(f_in.derivative((t_start_h + ramp_h) * 3600.0))) < 1.0e-14
    max_d_jump = float(np.max(np.abs(np.diff(dm_dt_an))))
    max_slope = float(np.max(np.abs(dm_dt_an)))
    assert max_d_jump < 0.02 * max_slope, (
        f"Discontinuity detected in dm/dt: max jump {max_d_jump:.3e} vs peak slope {max_slope:.3e}"
    )

    # Also verify legacy data_generation/simulation/events.py removed the 1.0 h clamp
    rng = np.random.default_rng(42)
    b_flow = VariableBounds(nominal=110.0, min=40.0, max=140.0)
    env = OperatingEnvelope(
        inlet_flow_kg_s=b_flow,
        outlet_flow_kg_s=b_flow,
        inlet_pressure_Pa=VariableBounds(7e6, 5e6, 7.5e6),
        inlet_temperature_K=VariableBounds(319.15, 300.0, 330.0),
        outlet_pressure_Pa=VariableBounds(6.5e6, 4e6, 7e6),
        outlet_temperature_K=VariableBounds(291.01, 280.0, 305.0),
        outlet_trip_pressure_barg=40.0,
    )
    ev = generate_event(
        rng,
        "inlet_reduction",
        110.0,
        env,
        event_time_hr=48.0,
        t_end_hr=240.0,
        parameters={"inlet_reduction": {"min_ramp_hr": 12.0, "max_ramp_hr": 12.0}},
    )
    assert ev.ramp_duration_hr == pytest.approx(12.0, abs=1.0e-9)
    sched = event_to_schedule(ev, t_end_hr=240.0)
    legacy_fn = make_absolute_bc(sched["times_hr"], sched["values"], sched["transition_time"])
    # In legacy event_to_schedule, the ramp starts at sched["times_hr"][1] over transition_time[1] (12.0 h)
    t_ramp0_h = float(sched["times_hr"][1])
    t_leg_h = np.linspace(t_ramp0_h, t_ramp0_h + 14.0, 1401)
    vals_leg = np.array([legacy_fn(float(t)) for t in t_leg_h * 3600.0])
    frac_leg = (vals_leg - ev.initial_value) / (ev.target_value - ev.initial_value)
    rise_leg_h = float(t_leg_h[np.searchsorted(frac_leg, 0.90)] - t_leg_h[np.searchsorted(frac_leg, 0.10)])
    assert 9.0 <= rise_leg_h <= 11.5


# ==============================================================================
# T-03: FIX-03 — True Endpoint Station Fluxes & Full 40-Node Temperatures
# ==============================================================================


def test_fix03_true_station_flows():
    """Verify FIX-03: during sharp inlet packing, `m_in_inst_kg_s != F_seg_kg_s[0]`
    and `len(T_node_K) == 40` (full 40-node spatial temperature field).
    """
    spec = {
        "scenario_id": "T03_PACK",
        "campaign_id": "test_defects",
        "event_type": "step_change",
        "p_anchor_bar": 62.0,
        "m_ss_kg_s": 100.0,
        "alpha_eps": 1.0,
        "k_c": 1.0,
        "is_steady_prefix": True,
        "thermal_mode": "pchip_instant",
        "seed": 202603,
        "event_params": {
            "event_start_h": 50.0,
            "ramp_duration_h": 0.25,
            "delta_m_kg_s": 28.0,
            "hold_duration_h": 12.0,
            "outlet_follow_frac": 0.0,
        },
    }
    rec = run_scenario_v4(spec)
    assert rec.accepted, f"Sharp packing scenario rejected: {rec.reason_code} ({rec.reason_detail})"

    # Full spatial dimensions
    assert rec.P_node_bar.shape == (961, 40)
    assert rec.F_seg_kg_s.shape == (961, 39)
    assert rec.T_node_K.shape == (961, 40)
    assert len(rec.T_node_K[0]) == 40
    assert np.all(np.isfinite(rec.T_node_K))

    # Endpoint pressure & temperature identities
    np.testing.assert_allclose(rec.P_in_bar, rec.P_node_bar[:, 0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rec.P_out_bar, rec.P_node_bar[:, 39], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rec.T_in_inst_K, rec.T_node_K[:, 0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rec.T_out_inst_K, rec.T_node_K[:, 39], rtol=0.0, atol=0.0)

    # During sharp inlet packing right at/after t = 50.25 h (step_idx = 201),
    # true boundary flux m_in_inst_kg_s MUST differ from interior staggered segment F_seg_kg_s[:, 0]
    pack_mask = (rec.t_s >= 50 * 3600) & (rec.t_s <= 52 * 3600)
    diff_in = np.abs(rec.m_in_inst_kg_s[pack_mask] - rec.F_seg_kg_s[pack_mask, 0])
    assert float(np.max(diff_in)) > 1.0, (
        f"Expected true boundary flux m_in_inst_kg_s != F_seg_kg_s[:, 0] during sharp packing; "
        f"max diff was only {float(np.max(diff_in)):.4e} kg/s"
    )
    # Specifically check at t = 50.25 h (k = 201, exact end of 15-min packing ramp)
    k_peak = int(round(50.25 * 3600 / 900))
    assert rec.m_in_inst_kg_s[k_peak] != pytest.approx(rec.F_seg_kg_s[k_peak, 0], abs=0.5)

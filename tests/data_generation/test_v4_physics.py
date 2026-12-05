"""Physics, B4 Inlet Policy & Dual Integral Mass-Balance Tests T-05, T-06 (SPEC-DG-V4.1 §§3.2-3.4 & §9.1).

Covers:
- T-05 (`test_b4_inlet_policy_reference`): Full-PDE B4 calibration reference under
  `policy="inlet"` converges with `k_c^{engine,inlet} in [0.83, 1.12]` and records
  alongside legacy `k_c^{split} = 0.9217 +/- 0.002`.
- T-06 (`test_dual_mass_closure_isothermal_and_diurnal`):
  - Under `isothermal_const`: `eps_baro < 2e-4` (and `M_EOS` vs `M_flow` `< 2e-4`).
  - Under `pchip_instant`: `eps_baro < 5e-4` and `eps_breath < 0.025`.
  - Under `pchip_damped_buried`: `eps_baro < 5e-4` and `eps_breath < 0.025`.
  - Plus `recovery_95_flag` identity, steady-prefix stillness, and config immutability.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from data_generation.runner import (
    SIM_CONFIG_JSON_PATH,
    run_b4_calibration_reference,
    run_scenario_v4,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ==============================================================================
# T-05: §3.4 Endpoint Capacitance Policy (`policy="inlet"`) B4 Calibration Check
# ==============================================================================


def test_b4_inlet_policy_reference():
    """Verify T-05 (SPEC-DG-V4.1 §3.4 & §9.1):

    - Full-PDE B4 calibration reference converges under `policy="inlet"`.
    - `k_c^{engine,inlet}` lies in `[0.83, 1.12]`.
    - Recorded alongside legacy `k_c^{split} = 0.9217 +/- 0.002`.
    - Reciprocal identity `k_c_engine * k_c_ols == 1.0` holds to machine precision.
    """
    cfg_hash_before = _sha256(SIM_CONFIG_JSON_PATH)
    ref = run_b4_calibration_reference(use_cache=False)

    assert ref["converged"] is True
    assert ref["capacitance_policy"] == "inlet"
    assert ref["k_c_inlet_in_valid_range"] is True

    kc_inlet = float(ref["k_c_engine_inlet"])
    kc_split = float(ref["k_c_engine_split"])

    assert 0.83 <= kc_inlet <= 1.12, (
        f"k_c_engine_inlet={kc_inlet:.5f} outside valid interval [0.83, 1.12]"
    )
    assert abs(kc_split - 0.9217) <= 0.002, (
        f"k_c_engine_split={kc_split:.5f} outside 0.9217 +/- 0.002"
    )
    assert abs(kc_inlet * float(ref["k_c_ols_inlet"]) - 1.0) < 1.0e-12
    assert abs(kc_split * float(ref["k_c_ols_split"]) - 1.0) < 1.0e-12
    assert float(ref["mean_station_rmse_inlet_bar"]) < 0.25
    assert _sha256(SIM_CONFIG_JSON_PATH) == cfg_hash_before


# ==============================================================================
# T-06: Gate B.2 Dual Integral Mass-Balance Closure (`isothermal_const` & Diurnal)
# ==============================================================================


def test_dual_mass_closure_isothermal_and_diurnal():
    """Verify T-06 (SPEC-DG-V4.1 §§3.2-3.3, Gate B.2 & §9.1):

    - Under `isothermal_const`: `eps_baro < 2e-4` AND `M_EOS` vs `M_flow` `< 2e-4`.
    - Under `pchip_instant`: `eps_baro < 5e-4` AND `eps_breath < 0.025`.
    - Under `pchip_damped_buried`: `eps_baro < 5e-4` AND `eps_breath < 0.025`.
    - Dynamic recovery flag `recovery_95_flag` matches `M_EOS >= 0.95 * M_steady(s)`.
    """
    cfg_hash_before = _sha256(SIM_CONFIG_JSON_PATH)

    base_spec = {
        "scenario_id": "T06_CLOSURE",
        "campaign_id": "test_physics",
        "event_type": "packing_unpacking",
        "p_anchor_bar": 66.0,
        "m_ss_kg_s": 108.0,
        "alpha_eps": 1.05,
        "k_c": 0.96,
        "dT_season_K": 2.0,
        "alpha_T_diurnal": 1.15,
        "is_steady_prefix": True,
        "seed": 202606,
    }

    # 1. Isothermal constant temperature verification: M_EOS == M_baro == M_flow
    iso_rec = run_scenario_v4(base_spec, thermal_mode_override="isothermal_const")
    assert iso_rec.accepted, f"isothermal_const rejected: {iso_rec.reason_code} ({iso_rec.reason_detail})"
    assert iso_rec.eps_baro < 2.0e-4, f"isothermal eps_baro={iso_rec.eps_baro:.3e} >= 2e-4"
    assert iso_rec.eps_breath < 2.0e-4, f"isothermal M_EOS vs M_flow={iso_rec.eps_breath:.3e} >= 2e-4"
    # Verify nodal temperature is strictly invariant in time
    assert float(np.max(np.abs(iso_rec.T_node_K - iso_rec.T_node_K[0:1, :]))) == 0.0

    # 2. Primary v4.1 thermal mode (`pchip_instant`): exact barotropic closure + bounded breathing
    inst_rec = run_scenario_v4(base_spec, thermal_mode_override="pchip_instant")
    assert inst_rec.accepted, f"pchip_instant rejected: {inst_rec.reason_code} ({inst_rec.reason_detail})"
    assert inst_rec.eps_baro < 5.0e-4, f"pchip_instant eps_baro={inst_rec.eps_baro:.3e} >= 5e-4"
    assert inst_rec.eps_breath < 0.025, f"pchip_instant eps_breath={inst_rec.eps_breath:.4f} >= 0.025"
    # Thermal breathing is physically present (> 0.1%) when Two-Scale temperatures vary
    assert inst_rec.eps_breath > 1.0e-3

    # 3. Buried-pipe damped thermal ablation mode (`pchip_damped_buried`)
    buried_rec = run_scenario_v4(base_spec, thermal_mode_override="pchip_damped_buried")
    assert buried_rec.accepted, f"pchip_damped_buried rejected: {buried_rec.reason_code} ({buried_rec.reason_detail})"
    assert buried_rec.eps_baro < 5.0e-4, f"pchip_damped_buried eps_baro={buried_rec.eps_baro:.3e} >= 5e-4"
    assert buried_rec.eps_breath < 0.025, f"pchip_damped_buried eps_breath={buried_rec.eps_breath:.4f} >= 0.025"

    # 4. Verify dynamic recovery flag & steady-prefix stillness on primary run
    expected_rec95 = inst_rec.linepack_eos_kg >= 0.95 * inst_rec.m_steady_ref_kg
    np.testing.assert_array_equal(inst_rec.recovery_95_flag, expected_rec95)
    assert np.all(inst_rec.m_steady_ref_kg == inst_rec.linepack_eos_kg[0])

    # Strict 48 h steady prefix stillness (Gate B.3)
    st_idx = np.flatnonzero(inst_rec.is_steady_prefix)
    assert st_idx.size == 193  # k = 0 .. 192 (0 .. 172800 s)
    assert float(np.max(np.abs(np.diff(inst_rec.P_node_bar[st_idx], axis=0))) / 900.0) <= 1.0e-6
    assert float(np.max(np.abs(np.diff(inst_rec.F_seg_kg_s[st_idx], axis=0))) / 900.0) <= 1.0e-5
    assert float(np.max(np.abs(np.diff(inst_rec.T_node_K[st_idx], axis=0))) / 900.0) <= 1.0e-6

    assert _sha256(SIM_CONFIG_JSON_PATH) == cfg_hash_before

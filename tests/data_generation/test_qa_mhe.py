"""
T-13: Gate B.4 Range-Normalized MHE Sensitivity Conditioning & Excitation Energy Tests.

Mandatory SPEC-DG-V4.1 §9.1 test:
- ``test_scaled_gramian_steady_vs_transient`` (T-13):
  * Central finite-difference Jacobian ``J = [dP_ends/dalpha_eps, dP_ends/dk_c]``
    with ``delta = +/-0.01``, scaled by prior Omega spans ``J_tilde = J * diag(1.00, 0.35)``.
  * Steady prefix window yields ``||dP_ends / dk_c||_inf < 1e-5 bar`` and
    ``||dP_ends / dalpha_eps||_2 > 0.5 bar``.
  * Active transient step/packing window (knots with ``|dP_ends/dt| > 0.15 bar/h``)
    yields ``cond_2(J_tilde^T J_tilde) < 500``.
"""

from __future__ import annotations

import numpy as np

from data_generation.events import build_scenario_boundaries
from data_generation.qa_audit import (
    compute_window_excitation_energy,
    evaluate_scenario_mhe_sensitivity,
)
from data_generation.runner import run_scenario_v4
from data_generation.sampling import ScenarioSpec, derive_scenario_seed, spawn_rng_streams


def test_scaled_gramian_steady_vs_transient():
    """
    SPEC-DG-V4.1 T-13 (Gate B.4 Identifiability):
    Verify on a real 240h sparse-BDF ``engine/`` v4 scenario with a 48h steady prefix
    followed by active packing/unpacking transient excitation that:
    1. Steady prefix window has ``a(tau) <= 1e-12 bar^2/s^2``,
       ``||dP_ends / dk_c||_inf < 1e-5 bar``, and ``||dP_ends / dalpha_eps||_2 > 0.5 bar``.
    2. Heavy transient active knots (``|dP_ends/dt| > 0.15 bar/h``) have
       ``a(tau) >= 1e-9 bar^2/s^2`` and range-scaled Gramian condition number
       ``cond_2(J_tilde^T J_tilde) < 500.0``.
    """
    seed_int, seed_hex = derive_scenario_seed(20261204, "cmp_t13_mhe", 0)
    rng_phys, _, _ = spawn_rng_streams(seed_int)

    spec = ScenarioSpec(
        scenario_id="cmp_t13_mhe__s000000",
        campaign_id="cmp_t13_mhe",
        sobol_idx=0,
        seed_hex=seed_hex,
        seed_int=seed_int,
        alpha_eps=1.00,
        k_c=0.95,
        lhs_eps_drift_prior_kg_s=0.0,
        p_anchor_bar=64.0,
        m_ss_kg_s=105.0,
        dT_season_K=0.0,
        alpha_T_diurnal=1.0,
        m_max_feasible_kg_s=135.0,
        p_out_steady_bar=58.0,
        m_steady_est_kg=2.5e7,
        T_in_base_K=319.15,
        T_out_base_K=291.01,
        event_family="packing_unpacking",
        history_pattern="stable",
        thermal_regime="nominal",
        stratum_key="packing_unpacking__stable__nominal",
        is_steady_prefix=True,
        split="train",
        thermal_mode="pchip_instant",
        capacitance_policy="inlet",
    )

    # Lock exact continuous BoundaryConditions across all central-FD perturbations
    bc_bundle = build_scenario_boundaries(spec, rng_physics=rng_phys)
    base_rec = run_scenario_v4(spec, bc_bundle_override=bc_bundle, check_gates=False)
    assert base_rec.accepted is True

    # Verify excitation energy a(tau) separation between steady prefix and transient window
    p_in_1h = base_rec.P_in_bar[::4]
    p_out_1h = base_rec.P_out_bar[::4]
    a_steady = compute_window_excitation_energy(p_in_1h[:13], p_out_1h[:13], dt_s=3600.0)
    a_trans = max(
        compute_window_excitation_energy(p_in_1h[i : i + 13], p_out_1h[i : i + 13], dt_s=3600.0)
        for i in range(49, len(p_in_1h) - 13)
    )
    assert a_steady <= 1.0e-12, f"Steady prefix a(tau)={a_steady:.3e} > 1e-12"
    assert a_trans >= 1.0e-9, f"Transient window max a(tau)={a_trans:.3e} < 1e-9"

    def _run_fd(a_val: float, k_val: float) -> dict:
        rec = run_scenario_v4(
            spec,
            alpha_eps_override=a_val,
            k_c_override=k_val,
            bc_bundle_override=bc_bundle,
            check_gates=False,
        )
        return rec.to_dict()

    sens = evaluate_scenario_mhe_sensitivity(
        _run_fd,
        alpha_eps=spec.alpha_eps,
        k_c=spec.k_c,
        delta_alpha=0.01,
        delta_kc=0.01,
        cadence_s=3600.0,
        active_dp_dt_bar_h=0.15,
        base_result=base_rec.to_dict(),
    )

    assert sens["has_steady_window"] is True
    assert sens["steady_dP_dkc_inf_bar"] < 1.0e-5, (
        f"Steady ||dP/dk_c||_inf = {sens['steady_dP_dkc_inf_bar']:.3e} bar >= 1e-5"
    )
    assert sens["steady_dP_dalpha_l2_bar"] > 0.5, (
        f"Steady ||dP/dalpha_eps||_2 = {sens['steady_dP_dalpha_l2_bar']:.4f} bar <= 0.5"
    )
    assert sens["n_active_knots"] >= 2, f"Expected active transient knots, got {sens['n_active_knots']}"
    assert sens["gramian_cond_2"] is not None and np.isfinite(sens["gramian_cond_2"])
    assert sens["gramian_cond_2"] < 500.0, (
        f"Transient cond_2(J_tilde^T J_tilde) = {sens['gramian_cond_2']:.2f} >= 500"
    )

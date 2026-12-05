"""
T-11 & Pillar A / Gate C.1 / Gate C.2 Causality, Allowlist, Lineage & Rejection-Audit Tests.

Mandatory SPEC-DG-V4.1 §9.1 test:
- ``test_zero_future_leakage_and_allowlist`` (T-11):
  * Adding a +25 kg/s step at ``t_0 + 1 s`` alters ``X_hist`` and ``P_0_ends`` by identically ``0.0``.
  * Injecting ``linepack_kg`` (and any other unmeasured state) into ``X_hist`` raises
    ``ObservabilityLeakageError``.

Additional Pillar A & Gate A.1/C.1 tests verify:
- Content-addressed ``assets_lock/`` SHA-256 verification and tamper detection.
- Clean-git production enforcement (``DirtyRepositoryError``).
- Gate A.1 conditional rejection bias checks over ``(alpha_eps, p_anchor)`` quintiles and event families.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.data_structures import BoundaryConditions

from data_generation.lineage import (
    DEFAULT_ENGINE_ASSETS,
    DirtyRepositoryError,
    build_dataset_card,
    get_git_lineage,
    lock_engine_assets,
    verify_assets_lock,
    write_dataset_card,
)
from data_generation.modal import build_dst1_interior_basis
from data_generation.observation import (
    ALLOWED_MODEL_INPUT_KEYS,
    ALLOWED_X_HIST_CHANNELS,
    ObservabilityLeakageError,
    derive_rng_obs_from_seed_hex,
    validate_model_input_keys,
    validate_observability_allowlist,
    validate_x_hist_channels,
)
from data_generation.prepare_ml import Phase2ProjectionConfig, extract_windows_from_trajectory
from data_generation.qa_audit import (
    audit_gate_a1_rejection_bias,
    prove_perturbation_causality,
)
from data_generation.quadrature import canonical_base_grid, compute_boundary_quadratures


def _build_synthetic_900s_trajectory(
    *,
    t0_perturb_s: float | None = None,
    step_kg_s: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    Build a 961-knot (240h, dt=900s) Phase-1-schema trajectory using exact GL-16
    piecewise boundary quadrature over continuous ``BoundaryConditions``.
    When ``t0_perturb_s`` is set, adds ``+step_kg_s`` for all ``t > t0_perturb_s``
    (splitting GL-16 at ``t0_perturb_s`` so the step at ``t_0 + 1 s`` enters only
    strictly future intervals ``t > t_0``).
    """
    step_idx, t_s = canonical_base_grid(total_duration_s=864_000, dt_base_s=900)
    t_f = t_s.astype(np.float64)
    n = t_s.size
    m_base = 110.0

    def _m_in(t):
        t_arr = np.asarray(t, dtype=np.float64)
        val = m_base + 5.0 * np.sin(2.0 * np.pi * t_arr / 86400.0)
        if t0_perturb_s is not None:
            val = np.where(t_arr > t0_perturb_s, val + step_kg_s, val)
        return float(val) if np.ndim(t) == 0 else val

    def _m_out(t):
        t_arr = np.asarray(t, dtype=np.float64)
        val = m_base - 3.0 * np.cos(2.0 * np.pi * t_arr / 86400.0)
        if t0_perturb_s is not None:
            val = np.where(t_arr > t0_perturb_s, val + step_kg_s, val)
        return float(val) if np.ndim(t) == 0 else val

    def _T_in(t):
        t_arr = np.asarray(t, dtype=np.float64)
        val = 319.15 + 2.0 * np.sin(2.0 * np.pi * t_arr / 86400.0)
        if t0_perturb_s is not None:
            val = np.where(t_arr > t0_perturb_s, val + 4.0, val)
        return float(val) if np.ndim(t) == 0 else val

    def _T_out(t):
        t_arr = np.asarray(t, dtype=np.float64)
        val = 291.01 + 1.5 * np.cos(2.0 * np.pi * t_arr / 86400.0)
        if t0_perturb_s is not None:
            val = np.where(t_arr > t0_perturb_s, val + 4.0, val)
        return float(val) if np.ndim(t) == 0 else val

    bc = BoundaryConditions(
        inlet_flow_func=_m_in,
        outlet_flow_func=_m_out,
        Tinlet_func=_T_in,
        Toutlet_func=_T_out,
    )
    bps = (t0_perturb_s,) if t0_perturb_s is not None else ()
    quads = compute_boundary_quadratures(bc, times_s=t_f, breakpoints_s=bps, order=16)

    p_in = 68.0 + 0.8 * np.sin(2.0 * np.pi * t_f / 86400.0)
    p_out = 62.5 + 0.6 * np.sin(2.0 * np.pi * t_f / 86400.0)
    if t0_perturb_s is not None:
        fut_mask = t_f > t0_perturb_s
        p_in[fut_mask] += 3.0
        p_out[fut_mask] += 2.5

    s_nodes = np.linspace(0.0, 1.0, 40)
    p_node = p_in[:, None] * (1.0 - s_nodes[None, :]) + p_out[:, None] * s_nodes[None, :]
    p_node[:, 1:-1] += 0.25 * np.sin(np.pi * s_nodes[None, 1:-1])

    m_in_inst = np.array([_m_in(float(tv)) for tv in t_f], dtype=np.float64)
    m_out_inst = np.array([_m_out(float(tv)) for tv in t_f], dtype=np.float64)
    T_in_inst = np.array([_T_in(float(tv)) for tv in t_f], dtype=np.float64)
    T_out_inst = np.array([_T_out(float(tv)) for tv in t_f], dtype=np.float64)

    s_seg = np.linspace(0.0, 1.0, 39)
    f_seg = m_in_inst[:, None] * (1.0 - s_seg[None, :]) + m_out_inst[:, None] * s_seg[None, :]
    t_node = T_in_inst[:, None] * (1.0 - s_nodes[None, :]) + T_out_inst[:, None] * s_nodes[None, :]

    m0 = 2.67772e7
    lp = m0 + 900.0 * np.cumsum(quads["m_in_quad_kg_s"] - quads["m_out_quad_kg_s"])
    lp[0] = m0

    return {
        "step_idx": step_idx,
        "t_s": t_s,
        "is_steady_prefix": t_s <= 48 * 3600,
        "P_in_bar": p_in,
        "P_out_bar": p_out,
        "m_in_inst_kg_s": m_in_inst,
        "m_out_inst_kg_s": m_out_inst,
        "T_in_inst_K": T_in_inst,
        "T_out_inst_K": T_out_inst,
        "m_in_quad_kg_s": quads["m_in_quad_kg_s"],
        "m_out_quad_kg_s": quads["m_out_quad_kg_s"],
        "T_in_quad_K": quads["T_in_quad_K"],
        "T_out_quad_K": quads["T_out_quad_K"],
        "P_in_quad_bar": p_in.copy(),
        "P_out_quad_bar": p_out.copy(),
        "P_node_bar": p_node,
        "F_seg_kg_s": f_seg,
        "T_node_K": t_node,
        "linepack_eos_kg": lp,
        "linepack_baro_kg": lp.copy(),
        "linepack_flow_kg": lp.copy(),
        "m_steady_ref_kg": np.full(n, m0, dtype=np.float64),
        "recovery_95_flag": lp >= 0.95 * m0,
    }


# ==============================================================================
# Mandatory Test T-11: Gates C.1 & C.2 (Zero Future Leakage & SCADA Allowlist)
# ==============================================================================


def test_zero_future_leakage_and_allowlist():
    """
    SPEC-DG-V4.1 T-11 (Gates C.1 & C.2):
    1. Adding a +25 kg/s step at ``t_0 + 1 s`` alters ``X_hist`` and ``P_0_ends``
       by identically ``0.0`` across all windows with origin ``<= t_0``, while
       strictly propagating into future ``U_fut`` for ``t > t_0``.
    2. Injecting ``linepack_kg`` (or any other unmeasured latent state) into
       ``X_hist`` or model inputs raises ``ObservabilityLeakageError``.
    """
    t0_s = 48 * 3600  # 48h forecast origin
    traj_base = _build_synthetic_900s_trajectory(t0_perturb_s=None, step_kg_s=0.0)
    traj_step = _build_synthetic_900s_trajectory(t0_perturb_s=float(t0_s) + 1.0, step_kg_s=25.0)

    seed_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    meta = {
        "scenario_id": "S_CAUSAL_T11",
        "campaign_id": "cmp_t11",
        "sobol_idx": 0,
        "seed_hex": seed_hex,
        "alpha_eps": 1.0,
        "k_c": 0.95,
        "lhs_eps_drift_prior_kg_s": 1.55,
        "split": "train",
    }

    psi = build_dst1_interior_basis(40)
    cfg = Phase2ProjectionConfig()

    w_base = extract_windows_from_trajectory(
        traj_base, meta, psi, cfg, rng_obs=derive_rng_obs_from_seed_hex(seed_hex), stride_h=6
    )
    w_step = extract_windows_from_trajectory(
        traj_step, meta, psi, cfg, rng_obs=derive_rng_obs_from_seed_hex(seed_hex), stride_h=6
    )

    t0_arr = w_base["t0_s"]
    assert np.array_equal(t0_arr, w_step["t0_s"])
    # Verify exact causal ordering: max(t_hist) == t0 < min(t_fut) == t0 + dt
    assert np.all(w_base["t_hist_s"][:, -1] == t0_arr)
    assert np.all(w_base["t_fut_s"][:, 0] == t0_arr + cfg.cadence_s)

    causal_mask = t0_arr <= t0_s
    assert int(np.sum(causal_mask)) >= 5

    diff_x_hist = float(np.max(np.abs(w_base["X_hist"][causal_mask] - w_step["X_hist"][causal_mask])))
    diff_p0_ends = float(np.max(np.abs(w_base["P_0_ends"][causal_mask] - w_step["P_0_ends"][causal_mask])))
    assert diff_x_hist == 0.0, f"Future +25 kg/s step at t0+1s leaked into X_hist: {diff_x_hist}"
    assert diff_p0_ends == 0.0, f"Future +25 kg/s step at t0+1s leaked into P_0_ends: {diff_p0_ends}"

    # Verify the +25 kg/s step at t0+1s actually modified future U_fut at origin t0_s
    at_t0 = t0_arr == t0_s
    assert np.any(at_t0)
    du_at_t0 = float(np.max(np.abs(w_step["U_fut"][at_t0] - w_base["U_fut"][at_t0])))
    assert du_at_t0 > 24.0, f"Expected ~25 kg/s perturbation in U_fut, got {du_at_t0}"

    # Also verify qa_audit.prove_perturbation_causality with +25 kg/s
    proof = prove_perturbation_causality(
        traj_base, meta, t0_s=t0_s, delta_m_kg_s=25.0, projection_cfg=cfg, psi_basis=psi
    )
    assert proof["passed"] is True
    assert proof["max_abs_diff_X_hist"] == 0.0
    assert proof["max_abs_diff_P_0_ends"] == 0.0
    assert proof["max_abs_diff_U_fut"] >= 24.9

    # ---- Gate C.2: Strict SCADA-Observability Allowlist ----
    # Valid inputs succeed cleanly
    validate_model_input_keys(ALLOWED_MODEL_INPUT_KEYS)
    validate_x_hist_channels(ALLOWED_X_HIST_CHANNELS)
    validate_observability_allowlist(
        {
            "X_hist": {ch: np.zeros(13) for ch in ALLOWED_X_HIST_CHANNELS},
            "P_0_ends": np.zeros(2),
            "U_fut": np.zeros((168, 4)),
        }
    )

    # Injecting linepack_kg into X_hist MUST raise ObservabilityLeakageError
    with pytest.raises(ObservabilityLeakageError):
        validate_x_hist_channels([*ALLOWED_X_HIST_CHANNELS, "linepack_kg"])

    with pytest.raises(ObservabilityLeakageError):
        validate_observability_allowlist(
            {
                "X_hist": {**{ch: np.zeros(13) for ch in ALLOWED_X_HIST_CHANNELS}, "linepack_kg": np.zeros(13)},
                "P_0_ends": np.zeros(2),
                "U_fut": np.zeros((168, 4)),
            }
        )

    # All other unmeasured physical states must likewise raise ObservabilityLeakageError
    for forbidden in (
        "linepack_kg",
        "m0_eos",
        "P_node_01",
        "P_node_38",
        "F_seg_00",
        "F_seg_38",
        "T_node_01",
        "T_node_38",
        "m_in_true",
        "alpha_eps",
        "k_c",
        "eps_drift_kg_s",
    ):
        with pytest.raises(ObservabilityLeakageError):
            validate_observability_allowlist([*ALLOWED_X_HIST_CHANNELS, forbidden])
        with pytest.raises(ObservabilityLeakageError):
            validate_model_input_keys([*ALLOWED_MODEL_INPUT_KEYS, forbidden])


# ==============================================================================
# Pillar A Lineage & Gate A.1 Conditional Rejection Audit Tests
# ==============================================================================


def test_pillar_a_assets_lock_and_dataset_card_lineage(tmp_path: Path):
    """Verify content-addressed assets_lock/, tamper detection, dual B4 k_c, and clean-git gate."""
    pool_dir = tmp_path / "physics_pool"
    locked = lock_engine_assets(pool_dir)
    assert set(locked.keys()) == set(DEFAULT_ENGINE_ASSETS.keys())

    # Exact canonical filename prefixes (<prefix>_<sha8>.<ext>)
    assert locked["pvt_table"]["locked_filename"].startswith("gerg2008_pvt_50x50_")
    assert locked["temperature_shape_model"]["locked_filename"].startswith("temperature_shape_model_")
    assert locked["elevation_survey"]["locked_filename"].startswith("elevation_profile_")
    assert locked["engine_vv_report"]["locked_filename"].startswith("engine_vv_report_")

    # Verification passes on intact lock
    ver_ok = verify_assets_lock(pool_dir, expected_assets=locked)
    assert ver_ok["passed"] is True

    # Build and write dataset_card.json recording both B4 k_c references
    card = build_dataset_card(
        campaign_id="cmp_unit_test",
        view_id="view_unit_test",
        physics_pool_dir=pool_dir,
        assets_lock=locked,
        b4_reference={"k_c_engine_inlet": 0.945, "eps_drift_inlet_kg_s": 1.58},
        production_mode=False,
    )
    card_path = write_dataset_card(card, pool_dir / "campaigns" / "cmp_unit_test" / "dataset_card.json")
    assert card_path.is_file()
    assert card["b4_calibration_reference"]["k_c_engine_split"] == pytest.approx(0.9217401351, abs=1e-4)
    assert card["b4_calibration_reference"]["k_c_engine_inlet"] == pytest.approx(0.945)
    assert card["b4_calibration_reference"]["inlet_kc_in_bounds"] is True
    for pkg in ("python", "numpy", "scipy", "numba", "CoolProp", "pyarrow", "torch"):
        assert pkg in card["packages"] and card["packages"][pkg] != "not_installed"

    # Production clean-git gate rejects dirty git_lineage
    with pytest.raises(DirtyRepositoryError):
        build_dataset_card(
            campaign_id="cmp_prod_fail",
            view_id="view_prod_fail",
            physics_pool_dir=pool_dir,
            assets_lock=locked,
            b4_reference={"k_c_engine_inlet": 0.95},
            git_lineage={"git_sha": "abc123", "git_dirty": True, "dirty_file_count": 1},
            production_mode=True,
        )

    # Tampering with a locked asset triggers SHA-256 verification failure
    tamper_file = pool_dir / locked["elevation_survey"]["locked_relpath"]
    tamper_file.write_text("x,z\n0,0\n", encoding="utf-8")
    ver_bad = verify_assets_lock(pool_dir, expected_assets=locked)
    assert ver_bad["passed"] is False
    assert len(ver_bad["errors"]) >= 1

    # Non-git temporary directory triggers DirtyRepositoryError when require_clean=True
    with pytest.raises(DirtyRepositoryError):
        get_git_lineage(repo_root=tmp_path, require_clean=True)


def test_gate_a1_conditional_rejection_quintile_audit():
    """Verify Gate A.1 catches both overall <92% and localized quintile/family <80% bias."""
    rng = np.random.default_rng(7)
    n = 250
    alpha = np.linspace(0.61, 1.59, n)
    p_anch = np.tile(np.linspace(48.5, 71.5, 25), n // 25)
    fams = np.tile(
        ["step_change", "ramp_transition", "packing_unpacking", "maintenance_intervention", "diurnal_demand_swing"],
        n // 5,
    )
    acc_df = pd.DataFrame(
        {
            "alpha_eps": alpha,
            "p_anchor_bar": p_anch,
            "event_family": fams,
            "is_ood": False,
        }
    )

    # Case 1: Zero rejections -> passes cleanly (100% everywhere)
    res_clean = audit_gate_a1_rejection_bias(acc_df, pd.DataFrame())
    assert res_clean["passed"] is True
    assert res_clean["overall_acceptance"] == pytest.approx(1.0)
    assert res_clean["min_cell_acceptance"] == pytest.approx(1.0)

    # Case 2: Overall >= 92% (250/255 = 98.0%), BUT 5 rejections concentrated in one corner cell
    # drops that single cell's acceptance to 10/(10+5)=66.7% < 80% -> MUST FAIL!
    rej_corner = pd.DataFrame(
        {
            "alpha_eps": np.full(5, 1.55),
            "p_anchor_bar": np.full(5, 49.0),
            "event_family": ["step_change"] * 5,
            "reason_code": ["PRESSURE_BOUNDS"] * 5,
        }
    )
    res_biased = audit_gate_a1_rejection_bias(acc_df, rej_corner)
    assert res_biased["overall_acceptance"] >= 0.92
    assert res_biased["min_cell_acceptance"] < 0.80
    assert res_biased["passed"] is False

"""T-09 and Virtual SCADA / observability allowlist tests (SPEC-DG-V4.1 §7.1, Gate C.2)."""

from __future__ import annotations

import numpy as np
import pytest

from data_generation.modal import build_dst1_interior_basis
from data_generation.observation import (
    ALLOWED_MODEL_INPUT_KEYS,
    ALLOWED_X_HIST_CHANNELS,
    ObservabilityLeakageError,
    VirtualSCADAConfig,
    apply_outlet_temperature_deadband,
    apply_virtual_scada,
    derive_rng_obs_from_seed_hex,
    derive_scenario_seed_hex,
    validate_model_input_keys,
    validate_observability_allowlist,
    validate_x_hist_channels,
)
from data_generation.prepare_ml import (
    Phase2ProjectionConfig,
    coarsen_trajectory_telescoping,
    extract_windows_from_trajectory,
)


def _make_synthetic_900s_traj(
    n_steps_900s: int = 961,
    T_out_fn=None,
) -> dict[str, np.ndarray]:
    t_s = np.arange(n_steps_900s, dtype=np.int32) * 900
    t_h = t_s.astype(np.float64) / 3600.0
    m_in = 100.0 + 10.0 * np.sin(2.0 * np.pi * t_h / 24.0)
    m_out = 100.0 + 8.0 * np.cos(2.0 * np.pi * t_h / 24.0)
    T_in = 319.15 + 1.5 * np.sin(2.0 * np.pi * t_h / 24.0)
    if T_out_fn is None:
        # Slow drift with sub-deadband segments (< 0.43 K) followed by larger excursions
        T_out = 291.0 + 0.20 * np.sin(2.0 * np.pi * t_h / 48.0) + 0.01 * np.maximum(0.0, t_h - 60.0)
    else:
        T_out = T_out_fn(t_h)

    s = np.linspace(0.0, 1.0, 40)
    P_in = 68.0 + 1.2 * np.sin(2.0 * np.pi * t_h / 36.0)
    P_out = 62.0 + 0.9 * np.cos(2.0 * np.pi * t_h / 36.0)
    P_node = (
        (1.0 - s)[None, :] * P_in[:, None]
        + s[None, :] * P_out[:, None]
        + 0.4 * np.sin(np.pi * s)[None, :]
        + 0.05 * np.sin(7.0 * np.pi * s)[None, :]
    )
    F_seg = 0.5 * (m_in + m_out)[:, None] + np.linspace(-1.0, 1.0, 39)[None, :] * (
        0.5 * (m_in - m_out)[:, None]
    )
    T_node = (1.0 - s)[None, :] * T_in[:, None] + s[None, :] * T_out[:, None]
    linepack = 2.67e7 + np.cumsum(m_in - m_out) * 900.0

    return {
        "step_idx": np.arange(n_steps_900s, dtype=np.int16),
        "t_s": t_s,
        "is_steady_prefix": t_s <= 172800,
        "P_in_bar": P_in,
        "P_out_bar": P_out,
        "m_in_inst_kg_s": m_in,
        "m_out_inst_kg_s": m_out,
        "T_in_inst_K": T_in,
        "T_out_inst_K": T_out,
        "m_in_quad_kg_s": m_in.copy(),
        "m_out_quad_kg_s": m_out.copy(),
        "T_in_quad_K": T_in.copy(),
        "T_out_quad_K": T_out.copy(),
        "P_in_quad_bar": P_in.copy(),
        "P_out_quad_bar": P_out.copy(),
        "P_node_bar": P_node,
        "F_seg_kg_s": F_seg,
        "T_node_K": T_node,
        "linepack_eos_kg": linepack,
        "linepack_baro_kg": linepack.copy(),
        "linepack_flow_kg": linepack.copy(),
        "m_steady_ref_kg": np.full(n_steps_900s, linepack[0], dtype=np.float64),
        "recovery_95_flag": np.ones(n_steps_900s, dtype=bool),
    }


def test_trajectory_deadband_and_clean_ufut():
    """T-09: Trajectory-first outlet temperature deadband continuity & zero-noise clean U_fut."""
    # Construct a piecewise outlet temperature signal that stays within +/- 0.35 K (< 0.43 K)
    # across the first 36h, then jumps by +0.80 K at t=36h, then stays within +/- 0.25 K
    # across window boundaries [12..72]h.
    def _t_out_profile(t_h: np.ndarray) -> np.ndarray:
        out = np.full_like(t_h, 291.0, dtype=np.float64)
        out = np.where(t_h < 36.0, 291.0 + 0.15 * np.sin(2.0 * np.pi * t_h / 12.0), out)
        out = np.where(
            (t_h >= 36.0) & (t_h < 100.0),
            291.85 + 0.12 * np.sin(2.0 * np.pi * t_h / 18.0),
            out,
        )
        out = np.where(t_h >= 100.0, 290.5 + 0.10 * np.cos(2.0 * np.pi * t_h / 24.0), out)
        return out

    traj_900s = _make_synthetic_900s_traj(961, T_out_fn=_t_out_profile)
    traj_1h = coarsen_trajectory_telescoping(traj_900s, cadence_s=3600, base_cadence_s=900)

    # 1. Verify exact deadband plateau semantics with zero noise first.
    cfg_zero_noise = VirtualSCADAConfig(
        sigma_p_bar=0.0,
        sigma_m_kg_s=0.0,
        sigma_T_K=0.0,
        enable_outlet_T_deadband=True,
        outlet_T_deadband_K=0.43,
        apply_inlet_drift=True,
        u_fut_meter_frame=True,
    )
    obs_det = apply_virtual_scada(
        traj_1h,
        eps_drift_kg_s=1.55,
        rng_obs=np.random.default_rng(101),
        config=cfg_zero_noise,
    )
    T_out_obs = obs_det["X_obs_full"][:, 5]
    T_out_tilde = obs_det["T_out_tilde"]

    # Initialized at T_out_obs(0) == T_out_tilde(0)
    assert T_out_obs[0] == T_out_tilde[0]
    # Across t = 0..35h, |T_out_tilde - T_out_obs[0]| <= 0.15 K < 0.43 K => strict plateau!
    assert np.all(T_out_obs[:36] == T_out_obs[0])
    # Step occurs at t_h = 36.0h, so backward interval [35, 36]h averages only 1/4 of the jump
    # (< 0.43 K) while [36, 37]h (index 37) carries the full +0.85 K jump (>= 0.43 K), then plateaus!
    assert abs(T_out_obs[37] - T_out_obs[36]) >= 0.43
    assert np.all(T_out_obs[37:100] == T_out_obs[37])

    # 2. Verify continuous trajectory-first deadband across overlapping windows AND
    #    identical U_fut (0.0 diff) across two distinct rng_obs noise seeds!
    psi = build_dst1_interior_basis(40)
    cfg_noisy = Phase2ProjectionConfig(
        cadence_s=3600,
        lookback_knots_lh=13,
        forecast_knots_lf=168,
        stride_train_h=6.0,
        virtual_scada=VirtualSCADAConfig(
            sigma_p_bar=0.03,
            sigma_m_kg_s=0.25,
            sigma_T_K=0.08,
            enable_outlet_T_deadband=True,
            outlet_T_deadband_K=0.43,
            apply_inlet_drift=True,
            u_fut_meter_frame=True,
        ),
    )
    meta = {
        "scenario_id": "S_T09",
        "seed_hex": derive_scenario_seed_hex(20261204, "cmp_test", 0),
        "lhs_eps_drift_prior_kg_s": 1.55,
        "alpha_eps": 1.0,
        "k_c": 1.0,
        "split": "train",
    }

    win_seed_a = extract_windows_from_trajectory(
        traj_900s, meta, psi, cfg_noisy, rng_obs=np.random.default_rng(11111)
    )
    win_seed_b = extract_windows_from_trajectory(
        traj_900s, meta, psi, cfg_noisy, rng_obs=np.random.default_rng(99999)
    )

    # U_fut must be IDENTICALLY 0.0 difference across distinct rng_obs seeds (zero future noise/deadband)!
    u_diff = np.max(np.abs(win_seed_a["U_fut"] - win_seed_b["U_fut"]))
    assert float(u_diff) == 0.0

    # Meanwhile X_hist MUST differ across distinct rng_obs seeds (noise is active).
    assert np.max(np.abs(win_seed_a["X_hist"] - win_seed_b["X_hist"])) > 0.05

    # Verify trajectory-first continuity across overlapping windows:
    # Window w has lookback [t0_w - 12h .. t0_w], window w+1 (stride=6h) has lookback
    # [t0_w - 6h .. t0_w + 6h], overlapping on 7 knots [6..12] of w == [0..6] of w+1.
    for w in range(win_seed_a["X_hist"].shape[0] - 1):
        np.testing.assert_array_equal(
            win_seed_a["X_hist"][w, 6:, 5],  # T_out in tail of window w
            win_seed_a["X_hist"][w + 1, :7, 5],  # T_out in head of window w+1
        )
        # Also verify P_0_ends == X_hist[-1, [0, 3]]
        np.testing.assert_array_equal(
            win_seed_a["P_0_ends"][w],
            win_seed_a["X_hist"][w, -1, [0, 3]],
        )

    # Verify u_fut_meter_frame=False removes eps_drift from U_fut[:, :, 0] by exact eps_drift.
    cfg_oracle = Phase2ProjectionConfig(
        cadence_s=3600,
        lookback_knots_lh=13,
        forecast_knots_lf=168,
        stride_train_h=6.0,
        virtual_scada=VirtualSCADAConfig(
            apply_inlet_drift=True,
            u_fut_meter_frame=False,
        ),
    )
    win_oracle = extract_windows_from_trajectory(
        traj_900s, meta, psi, cfg_oracle, rng_obs=np.random.default_rng(11111)
    )
    np.testing.assert_allclose(
        win_seed_a["U_fut"][:, :, 0] - win_oracle["U_fut"][:, :, 0],
        1.55,
        atol=1e-5,
    )


def test_deadband_threshold_boundary_behavior():
    """Verify exact >= 0.43 K update rule and initialization at index 0."""
    t_tilde = np.array([290.0, 290.42, 290.4299, 290.43, 290.10, 289.99], dtype=np.float64)
    out = apply_outlet_temperature_deadband(t_tilde, deadband_K=0.43)
    np.testing.assert_allclose(out, [290.0, 290.0, 290.0, 290.43, 290.43, 289.99], atol=1e-12)


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "linepack_kg",
        "m0_eos",
        "P_node_01",
        "P_node_19",
        "P_node_38",
        "F_seg_00",
        "F_seg_38",
        "delta_F_seg_12",
        "T_node_01",
        "T_node_38",
        "m_in_true",
        "alpha_eps",
        "k_c",
        "eps_drift_kg_s",
        "mode_psi_00",
    ],
)
def test_observability_allowlist_rejects_unmeasured_states(forbidden_key: str):
    """Gate C.2: Every unmeasured state raises ObservabilityLeakageError."""
    # Valid inputs pass
    validate_model_input_keys(ALLOWED_MODEL_INPUT_KEYS)
    validate_x_hist_channels(ALLOWED_X_HIST_CHANNELS)
    validate_observability_allowlist({"X_hist": None, "P_0_ends": None, "U_fut": None})

    # Injecting any unmeasured state into model input keys fails
    with pytest.raises(ObservabilityLeakageError):
        validate_model_input_keys(["X_hist", "P_0_ends", "U_fut", forbidden_key])

    # Injecting any unmeasured state into X_hist channels fails
    with pytest.raises(ObservabilityLeakageError):
        validate_x_hist_channels([*ALLOWED_X_HIST_CHANNELS, forbidden_key])

    # Injecting into nested X_hist mapping fails
    with pytest.raises(ObservabilityLeakageError):
        validate_observability_allowlist({"X_hist": {"P_in": 60.0, forbidden_key: 1.0}})


def test_rng_obs_derivation_matches_seed_sequence_contract():
    """Verify deterministic HMAC-SHA256 seed_hex -> SeedSequence.spawn(3)[1] contract (§4.3)."""
    seed_hex = derive_scenario_seed_hex(20261204, "cmp_202612_pilot_s128", 7)
    assert len(seed_hex) == 32
    rng_a = derive_rng_obs_from_seed_hex(seed_hex)
    expected_child = np.random.SeedSequence(int(seed_hex, 16)).spawn(3)[1]
    rng_b = np.random.default_rng(expected_child)
    np.testing.assert_array_equal(rng_a.normal(size=64), rng_b.normal(size=64))

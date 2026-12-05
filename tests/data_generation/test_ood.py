"""
SPEC-DG-V4.1 Verification Tests for WS-2 Permanently Frozen OOD Packs
(`data_generation/ood_generators.py`).

Includes mandatory automated test:
  - T-08: `test_functional_ood_bounded_inventory_and_c1_taper`
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from data_generation.ood_generators import (
    ALL_OOD_PACK_NAMES,
    OOD_PACK_AMPLITUDE,
    OOD_PACK_CORNER_MHE,
    OOD_PACK_FUNCTIONAL,
    CoupledWaveformCallable,
    generate_ood_amplitude_pack,
    generate_ood_corner_mhe_pack,
    generate_ood_functional_zeroshot_pack,
    generate_ood_packs,
    generate_ood_packs_from_config,
)
from data_generation.sampling import sample_campaign_from_config

REPO_ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# T-08 (MANDATORY): Functional OOD Coupled Bounded-Inventory & C^1 Onset Taper
# ==============================================================================


def test_functional_ood_bounded_inventory_and_c1_taper():
    """
    SPEC-DG-V4.1 T-08 (§5.2.3):
    Across 30 GRF (15 Matern-5/2) + Schroeder (15 multi-sine) profiles:
      - |m'(48 h)| < 1e-9 kg/s^2 (both analytical and numerical finite difference)
      - |dF/dt| <= 2.0 kg/s^2 everywhere over [0, 240] h
      - max_t |int_{48h}^t (m_in - m_out) dxi| <= 0.0601 * M_steady(s)
      - |d_zeta_pack(t)| <= 25.0 kg/s and |dm_thru(t)| <= 0.25 * m_ss
      - Strict 48 h flat hold on [0, 48] h and exact FTC agreement with zeta_pack(t).
    """
    specs = generate_ood_functional_zeroshot_pack(n_scenarios=30, master_seed=20261204)
    assert len(specs) == 30

    grf_specs = [s for s in specs if s.event_params["waveform_kind"] == "matern52_grf"]
    sch_specs = [s for s in specs if s.event_params["waveform_kind"] == "schroeder_multisine"]
    assert len(grf_specs) == 15
    assert len(sch_specs) == 15

    t48 = 48.0 * 3600.0
    # Dense 5-minute grid over (48h, 240h] plus fine 60s grid across [48h, 50h] taper
    t_pre = np.linspace(0.0, t48, 49, dtype=np.float64)
    t_taper = np.linspace(t48, 50.0 * 3600.0, 121, dtype=np.float64)
    t_post = np.linspace(50.0 * 3600.0, 240.0 * 3600.0, 190 * 12 + 1, dtype=np.float64)
    t_dyn = np.unique(np.concatenate([t_taper, t_post]))

    for spec in specs:
        assert spec.is_ood is True
        assert spec.is_steady_prefix is True
        assert spec.event_family == "ood_functional"
        assert spec.event_type == "ood_functional"
        assert isinstance(spec.custom_flow_waveform, CoupledWaveformCallable)

        # Verify multiprocessing picklability roundtrip
        wf = pickle.loads(pickle.dumps(spec.custom_flow_waveform))
        assert wf.breakpoints_s == (48.0 * 3600.0, 50.0 * 3600.0)

        # 1. Exact flat hold during [0, 48] h
        np.testing.assert_allclose(wf.m_in(t_pre), spec.m_ss_kg_s, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(wf.m_out(t_pre), spec.m_ss_kg_s, rtol=0.0, atol=1e-12)

        # 2. C^1 onset at t = 48 h: |m'(48 h)| < 1e-9 kg/s^2 (analytic + finite diff)
        assert abs(wf.dm_in_dt(t48)) < 1.0e-9
        assert abs(wf.dm_out_dt(t48)) < 1.0e-9
        eps = 1.0e-4
        fd_in_right = abs((wf.m_in(t48 + eps) - wf.m_in(t48)) / eps)
        fd_out_right = abs((wf.m_out(t48 + eps) - wf.m_out(t48)) / eps)
        fd_in_cen = abs((wf.m_in(t48 + eps) - wf.m_in(t48 - eps)) / (2.0 * eps))
        fd_out_cen = abs((wf.m_out(t48 + eps) - wf.m_out(t48 - eps)) / (2.0 * eps))
        assert max(fd_in_right, fd_out_right, fd_in_cen, fd_out_cen) < 1.0e-9

        # 3. Evaluate waveforms over [48h, 240h]
        m_in = wf.m_in(t_dyn)
        m_out = wf.m_out(t_dyn)
        dm_in_dt = wf.dm_in_dt(t_dyn)
        dm_out_dt = wf.dm_out_dt(t_dyn)
        dm_thru = wf.dm_thru_tapered(t_dyn)
        zeta_exact = wf.zeta_pack(t_dyn)

        assert np.all(np.isfinite(m_in)) and np.all(np.isfinite(m_out))

        # 4. Slew bound: |dF/dt| <= 2.0 kg/s^2 (both analytical and discrete)
        fd_slew_in = float(np.max(np.abs(np.diff(m_in) / np.diff(t_dyn))))
        fd_slew_out = float(np.max(np.abs(np.diff(m_out) / np.diff(t_dyn))))
        assert float(np.max(np.abs(dm_in_dt))) <= 2.0
        assert float(np.max(np.abs(dm_out_dt))) <= 2.0
        assert max(fd_slew_in, fd_slew_out) <= 2.0

        # 5. Throughput & inventory rate bounds
        assert float(np.max(np.abs(dm_thru))) <= 0.25 * spec.m_ss_kg_s + 1e-9
        assert float(np.max(np.abs(m_in - m_out))) <= 25.0 + 1e-9

        # 6. Exact bounded cumulative inventory via numerical quadrature
        cum_mass = cumulative_trapezoid(m_in - m_out, t_dyn, initial=0.0)
        max_cum_mass = float(np.max(np.abs(cum_mass)))
        assert max_cum_mass <= 0.0601 * spec.m_steady_est_kg, (
            f"{spec.scenario_id}: max_cum_mass={max_cum_mass:.1f} > 0.0601 * {spec.m_steady_est_kg:.1f}"
        )
        # Verify FTC consistency against analytical zeta_pack(t)
        ftc_rel_err = float(np.max(np.abs(cum_mass - zeta_exact)) / spec.m_steady_est_kg)
        assert ftc_rel_err < 1.0e-4

        # 7. Non-degenerate post-prefix excitation (>= 1.0 kg/s for Gate B.3)
        max_exc = float(
            max(np.max(np.abs(m_in - spec.m_ss_kg_s)), np.max(np.abs(m_out - spec.m_ss_kg_s)))
        )
        assert max_exc >= 5.0

        # 8. Waveform-specific parameter contracts
        if wf.waveform_kind == "matern52_grf":
            assert 3.0 <= wf.ell_t_thru_h <= 18.0
            assert 3.0 <= wf.ell_t_zeta_h <= 18.0
        else:
            assert len(wf.freqs_inv_h) == 16
            assert wf.freqs_inv_h[0] == pytest.approx(1.0 / 72.0)
            assert wf.freqs_inv_h[-1] == pytest.approx(1.0 / 3.0)
            k = np.arange(1, 17, dtype=np.float64)
            np.testing.assert_allclose(wf.schroeder_phases, -np.pi * k * (k - 1.0) / 16.0)


# ==============================================================================
# Amplitude & Corner-MHE OOD Pack Verification + Cross-Suite Disjointness
# ==============================================================================


def test_ood_amplitude_and_corner_mhe_packs_and_disjoint_seeds():
    """Verify §5.2.1 (amplitude), §5.2.2 (all 8 MHE corners), and Gate C.1 seed disjointness."""
    amp_specs = generate_ood_amplitude_pack(n_scenarios=30, master_seed=20261204)
    assert len(amp_specs) == 30
    low_suction = [s for s in amp_specs if s.event_params["amplitude_subregime"] == "low_suction_trip"]
    high_thru = [s for s in amp_specs if s.event_params["amplitude_subregime"] == "high_throughput_pressure"]
    assert len(low_suction) == 15 and len(high_thru) == 15
    assert all(s.p_anchor_bar < 48.0 and s.p_out_steady_bar >= 38.0 for s in low_suction)
    assert all(s.p_anchor_bar > 72.0 and s.m_ss_kg_s <= 145.0 for s in high_thru)
    assert max(s.event_params["peak_flow_kg_s"] for s in high_thru) >= 138.0

    corner_specs = generate_ood_corner_mhe_pack(n_scenarios=30, master_seed=20261204)
    assert len(corner_specs) == 30
    seen_corners = set()
    for s in corner_specs:
        assert s.is_steady_prefix is True
        assert s.event_family == "ood_corner_mhe"
        seen_corners.add(s.event_params["corner_idx"])
        assert (0.60 <= s.alpha_eps <= 0.65) or (1.55 <= s.alpha_eps <= 1.60)
        assert (0.80 <= s.k_c <= 0.82) or (1.13 <= s.k_c <= 1.15)
        assert (-1.50 <= s.lhs_eps_drift_prior_kg_s <= -1.35) or (
            2.80 <= s.lhs_eps_drift_prior_kg_s <= 3.00
        )
    assert seen_corners == set(range(8)), f"Missing MHE corners: {set(range(8)) - seen_corners}"

    # Verify pilot YAML generates 3x10 OOD packs with strictly disjoint scenario_id & seed_hex vs main pool
    pilot_cfg_path = REPO_ROOT / "configs" / "dg_v4_1_pilot.yaml"
    main_specs = sample_campaign_from_config(pilot_cfg_path)
    ood_packs = generate_ood_packs_from_config(pilot_cfg_path)
    assert set(ood_packs.keys()) == set(ALL_OOD_PACK_NAMES)
    for name, pack in ood_packs.items():
        assert len(pack) == 10
        assert all(s.split == name and s.is_ood for s in pack)

    # Disjoint scenario_id and seed_hex across train/val/test and all 3 OOD packs
    all_groups = {
        "train": [s for s in main_specs if s.split == "train"],
        "val": [s for s in main_specs if s.split == "val"],
        "test": [s for s in main_specs if s.split == "test"],
        **ood_packs,
    }
    seen_sids: set[str] = set()
    seen_seeds: set[str] = set()
    for gname, gspecs in all_groups.items():
        g_sids = {s.scenario_id for s in gspecs}
        g_seeds = {s.seed_hex for s in gspecs}
        assert seen_sids.isdisjoint(g_sids), f"Duplicate scenario_id in {gname}"
        assert seen_seeds.isdisjoint(g_seeds), f"Duplicate seed_hex in {gname}"
        seen_sids |= g_sids
        seen_seeds |= g_seeds

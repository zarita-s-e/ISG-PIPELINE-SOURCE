"""
SPEC-DG-V4.1 Verification Tests for WS-2 Sampling, Conditional Feasibility,
Seeding, Stratification, FIX-04/FIX-05, and Phase-1 Physics Pool I/O.

Includes mandatory automated test:
  - T-07: `test_sobol_power2_and_conditional_m_ss`
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import pickle
import stat
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data_generation.pool_io import (
    REQUIRED_FOOTER_METADATA_KEYS,
    TRAJECTORY_SCHEMA_ID,
    get_sobol_cursor,
    is_sealed,
    iter_view_trajectories,
    load_pool_registry,
    read_scenario_trajectory,
    resolve_view,
    seal_campaign,
    unnest_trajectory_table,
    update_pool_registry,
    write_campaign_pool,
    write_ood_pack,
    write_view,
)
from data_generation.sampling import (
    ACTIVE_EVENT_FAMILIES,
    OmegaBounds,
    ScenarioSpec,
    derive_scenario_seed,
    get_steady_feasibility_solver,
    load_v4_1_config,
    sample_campaign_from_config,
    sample_sobol_campaign,
    sample_sobol_unit_hypercube,
    spawn_rng_streams,
)
from engine.data_structures import FluidConfig, OperatingConditions
from engine.friction import create_friction_factor_function
from engine.steady_state import solve_steady_state

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_SIM_JSON = REPO_ROOT / "configs" / "simulation_config.json"


# ==============================================================================
# T-07 (MANDATORY): Power-of-2 Scrambled Sobol + Conditional m_ss Feasibility
# ==============================================================================


def test_sobol_power2_and_conditional_m_ss():
    """
    SPEC-DG-V4.1 T-07 (§4.1):
    - 2^7 = 128 Sobol draws emit zero QMC warnings.
    - Every draw satisfies P_39^steady(0) >= 38.0 bar and Omega bounds.
    - fast_forward(128) matches slice [128:256] of a 2^8 = 256 draw to 0.0.
    - High-roughness / low-pressure corner triggers exact brentq cap m_max < 135.0.
    """
    solver = get_steady_feasibility_solver()
    bounds = OmegaBounds()

    # 1. Zero QMC warnings for 2^7 = 128 draw and exact fast_forward(128) parity
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u_256 = sample_sobol_unit_hypercube(sobol_exponent_m=8, master_seed=20261204, sobol_cursor=0)
        u_first_128 = sample_sobol_unit_hypercube(sobol_exponent_m=7, master_seed=20261204, sobol_cursor=0)
        u_next_128 = sample_sobol_unit_hypercube(sobol_exponent_m=7, master_seed=20261204, sobol_cursor=128)

    assert len(caught) == 0, f"Unexpected QMC warnings: {[str(w.message) for w in caught]}"
    assert u_256.shape == (256, 7)
    assert u_first_128.shape == (128, 7)
    assert u_next_128.shape == (128, 7)
    assert float(np.max(np.abs(u_first_128 - u_256[:128]))) == 0.0
    assert float(np.max(np.abs(u_next_128 - u_256[128:256]))) == 0.0

    # 2. Full 2^7 = 128 campaign sampling with zero warnings & strict P_39 >= 38.0 bar
    with warnings.catch_warnings(record=True) as caught_camp:
        warnings.simplefilter("always")
        specs = sample_sobol_campaign(
            campaign_id="cmp_t07_pilot",
            sobol_exponent_m=7,
            master_seed=20261204,
            sobol_cursor=0,
            omega_bounds=bounds,
            solver=solver,
        )

    assert len(caught_camp) == 0, f"Unexpected warnings: {[str(w.message) for w in caught_camp]}"
    assert len(specs) == 128

    for spec in specs:
        assert bounds.alpha_eps[0] <= spec.alpha_eps <= bounds.alpha_eps[1]
        assert bounds.k_c[0] <= spec.k_c <= bounds.k_c[1]
        assert bounds.lhs_eps_drift_prior_kg_s[0] <= spec.lhs_eps_drift_prior_kg_s <= bounds.lhs_eps_drift_prior_kg_s[1]
        assert bounds.p_anchor_bar[0] <= spec.p_anchor_bar <= bounds.p_anchor_bar[1]
        assert bounds.m_ss_bounds_kg_s[0] <= spec.m_ss_kg_s <= spec.m_max_feasible_kg_s <= bounds.m_ss_bounds_kg_s[1]
        assert bounds.dT_season_K[0] <= spec.dT_season_K <= bounds.dT_season_K[1]
        assert bounds.alpha_T_diurnal[0] <= spec.alpha_T_diurnal <= bounds.alpha_T_diurnal[1]
        assert spec.p_out_steady_bar >= 38.0
        # Independently verify with steady marching solver
        p_out_check = solver.steady_outlet_pressure_bar(
            spec.p_anchor_bar, spec.m_ss_kg_s, spec.alpha_eps, spec.T_in_base_K, spec.T_out_base_K
        )
        assert p_out_check >= 38.0
        assert spec.m_steady_est_kg > 1.0e7

    # 3. Verify conditional brentq cap actively engages in high-roughness / low-pressure corner
    p_uncapped = solver.steady_outlet_pressure_bar(48.0, 135.0, 1.60, 327.15, 299.01)
    assert p_uncapped < 38.0, f"Expected corner (48 bar, alpha=1.60, m=135) < 38 bar, got {p_uncapped}"
    m_cap = solver.compute_m_max(48.0, 1.60, 327.15, 299.01)
    assert 45.0 < m_cap < 135.0
    p_at_cap = solver.steady_outlet_pressure_bar(48.0, m_cap, 1.60, 327.15, 299.01)
    assert abs(p_at_cap - 38.0) < 1e-3
    assert p_at_cap >= 38.0


# ==============================================================================
# Additional Sampling, Seeding, Stratification & Exact Engine Parity Tests
# ==============================================================================


def test_steady_march_matches_engine_solve_steady_state_exact():
    """Verify Numba steady-state feasibility kernel matches engine.steady_state bit-for-bit."""
    solver = get_steady_feasibility_solver()
    fluid = FluidConfig(
        name="Multi-Component Mixture",
        viscosity=None,
        viscosity_func=solver.viscosity_func,
    )
    for p_bar, m_ss, alpha_eps in [(70.0, 113.3, 1.0), (50.0, 75.0, 1.55), (62.5, 130.0, 0.65)]:
        fric = create_friction_factor_function(
            solver.pipe_cfg, fluid, solver.rho_func, verbose=False, roughness_multiplier=alpha_eps
        )
        op = OperatingConditions(
            mass_flow=m_ss,
            p_inlet=p_bar * 1.0e5,
            p_outlet=50.0e5,
            T_inlet=319.15,
            T_outlet=291.01,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            p_eng = solve_steady_state(
                solver.pipe_cfg, fluid, op, solver.rho_func, fric, fixed_mass_flow=True
            )
        p_fast = solver.march_steady_profile_Pa(p_bar, m_ss, alpha_eps, 319.15, 291.01)
        assert float(np.max(np.abs(p_eng - p_fast))) < 1.0e-9


def test_hierarchical_hmac_seeding_and_stratified_splits():
    """Verify §4.3 HMAC-SHA256 seeding, >=35% steady_prefix in EVERY stratum, and 70/15/15 splits."""
    s_int_a, s_hex_a = derive_scenario_seed(20261204, "cmp_a", 7)
    s_int_b, s_hex_b = derive_scenario_seed(20261204, "cmp_a", 7)
    s_int_c, s_hex_c = derive_scenario_seed(20261204, "cmp_b", 7)

    assert s_int_a == s_int_b and s_hex_a == s_hex_b
    assert len(s_hex_a) == 32
    assert int(s_hex_a, 16) == s_int_a
    assert s_hex_a != s_hex_c

    # Verify independent child stream parity with SeedSequence(int(seed_hex, 16)).spawn(3)
    r_phys, r_obs, r_split = spawn_rng_streams(s_hex_a)
    ref_obs = np.random.default_rng(np.random.SeedSequence(int(s_hex_a, 16)).spawn(3)[1])
    np.testing.assert_array_equal(r_obs.standard_normal(16), ref_obs.standard_normal(16))
    assert r_phys.random() != r_split.random()

    # Check stratification & steady-prefix guarantees on pilot config
    specs = sample_campaign_from_config(REPO_ROOT / "configs" / "dg_v4_1_pilot.yaml")
    assert len(specs) == 128
    assert len({s.scenario_id for s in specs}) == 128
    assert len({s.seed_hex for s in specs}) == 128
    assert set(s.event_family for s in specs) == set(ACTIVE_EVENT_FAMILIES)
    assert all(s.event_type == s.event_family for s in specs)

    # Strict >= 35% steady_prefix in EVERY stratum_key
    by_stratum: dict[str, list[bool]] = {}
    for s in specs:
        assert s.stratum_key == f"{s.event_family}__{s.history_pattern}__{s.thermal_regime}"
        by_stratum.setdefault(s.stratum_key, []).append(s.is_steady_prefix)
    for skey, flags in by_stratum.items():
        frac = sum(flags) / len(flags)
        assert frac >= 0.35, f"Stratum {skey} has steady_prefix fraction {frac:.3f} < 0.35"

    # Stratified 70/15/15 split check + steady_prefix balance across ALL 3 splits (N=128 & N=2048)
    for label, cfg_specs in (
        ("pilot_128", specs),
        (
            "prod_2048",
            sample_campaign_from_config(REPO_ROOT / "configs" / "dg_v4_1_prod.yaml"),
        ),
    ):
        split_counts = Counter(s.split for s in cfg_specs)
        assert set(split_counts.keys()) == {"train", "val", "test"}, label
        assert abs(split_counts["train"] / len(cfg_specs) - 0.70) < 0.03, label
        assert abs(split_counts["val"] / len(cfg_specs) - 0.15) < 0.03, label
        assert abs(split_counts["test"] / len(cfg_specs) - 0.15) < 0.03, label

        by_st: dict[str, list[bool]] = {}
        for s in cfg_specs:
            by_st.setdefault(s.stratum_key, []).append(s.is_steady_prefix)
        for skey, flags in by_st.items():
            assert sum(flags) / len(flags) >= 0.35, f"{label} stratum {skey} < 0.35"

        overall_sp = sum(s.is_steady_prefix for s in cfg_specs) / len(cfg_specs)
        for sp_name in ("train", "val", "test"):
            sp_specs = [s for s in cfg_specs if s.split == sp_name]
            sp_frac = sum(s.is_steady_prefix for s in sp_specs) / len(sp_specs)
            assert 0.35 <= sp_frac <= 0.48, (
                f"{label} split={sp_name} steady_prefix frac={sp_frac:.3f} outside [0.35, 0.48]"
            )
            assert abs(sp_frac - overall_sp) < 0.05, (
                f"{label} split={sp_name} steady_prefix frac={sp_frac:.3f} vs overall={overall_sp:.3f}"
            )

    # Picklability for multiprocessing workers
    rt = pickle.loads(pickle.dumps(specs[0]))
    assert rt == specs[0]


# ==============================================================================
# FIX-04, FIX-05 & Canonical Configs Verification
# ==============================================================================


def test_fix04_fix05_configs_and_no_fastparquet():
    """Verify FIX-04 YAML updates, FIX-05 pyarrow-only requirements, and pilot/prod configs."""
    val_yaml = yaml.safe_load(
        (REPO_ROOT / "data_generation" / "configs" / "validation.yaml").read_text()
    )
    assert val_yaml["linepack_bounds"]["M_nom_tonnes"] == pytest.approx(26777.2)
    assert val_yaml["linepack_bounds"]["M_nom_kg"] == pytest.approx(26777200.0)

    env_yaml = yaml.safe_load(
        (REPO_ROOT / "data_generation" / "configs" / "envelope.yaml").read_text()
    )
    assert "omega_sobol" in env_yaml
    assert env_yaml["omega_sobol"]["alpha_eps"] == [0.60, 1.60]
    assert env_yaml["omega_sobol"]["p_out_steady_floor_bar"] == pytest.approx(38.0)

    req_txt = (REPO_ROOT / "requirements.txt").read_text()
    assert "fastparquet" not in req_txt.lower()
    assert "pyarrow" in req_txt.lower()

    prod_cfg = load_v4_1_config(REPO_ROOT / "configs" / "dg_v4_1_prod.yaml")
    pilot_cfg = load_v4_1_config(REPO_ROOT / "configs" / "dg_v4_1_pilot.yaml")
    assert prod_cfg["pool"]["sobol_exponent_m"] == 11
    assert prod_cfg["pool"]["ood_counts"]["ood_v4_0_functional_zeroshot"] == 30
    assert pilot_cfg["pool"]["sobol_exponent_m"] == 7
    assert pilot_cfg["pool"]["campaign_id"] == "cmp_202612_pilot_s128"
    assert pilot_cfg["pool"]["view_id"] == "pool-v4.1-pilot"
    assert pilot_cfg["pool"]["ood_counts"] == {
        "ood_v4_0_amplitude": 10,
        "ood_v4_0_corner_mhe": 10,
        "ood_v4_0_functional_zeroshot": 10,
    }


# ==============================================================================
# Phase-1 Physics Pool I/O (`pool_io.py`) Full Roundtrip & Sealing Tests
# ==============================================================================


def _make_dummy_traj_record(spec: ScenarioSpec, accepted: bool = True) -> dict:
    n = 961
    step_idx = np.arange(n, dtype=np.int16)
    t_s = step_idx.astype(np.int32) * np.int32(900)
    if not accepted:
        return {
            "accepted": False,
            "reason_code": "SOLVER_DIVERGENCE",
            "reason_detail": "Synthetic test failure",
            "t_fail_s": 18000.0,
            "runtime_s": 0.12,
            "t_s": t_s[:5],
            "P_in_bar": np.full(5, spec.p_anchor_bar),
            "P_out_bar": np.full(5, spec.p_out_steady_bar),
            "m_in_inst_kg_s": np.full(5, spec.m_ss_kg_s),
            "m_out_inst_kg_s": np.full(5, spec.m_ss_kg_s),
        }

    p_node = np.linspace(spec.p_anchor_bar, spec.p_out_steady_bar, 40)[None, :].repeat(n, axis=0)
    f_seg = np.full((n, 39), spec.m_ss_kg_s, dtype=np.float64)
    t_node = np.linspace(spec.T_in_base_K, spec.T_out_base_K, 40)[None, :].repeat(n, axis=0)
    lp = np.full(n, spec.m_steady_est_kg, dtype=np.float64)
    is_steady = (t_s <= 172800) if spec.is_steady_prefix else np.zeros(n, dtype=bool)
    return {
        "accepted": True,
        "reason_code": "",
        "reason_detail": "",
        "t_fail_s": np.nan,
        "runtime_s": 0.25,
        "eps_baro": 1.0e-5,
        "eps_breath": 0.015,
        "max_abs_dm_post_prefix_kg_s": 12.5,
        "step_idx": step_idx,
        "t_s": t_s,
        "is_steady_prefix": is_steady,
        "P_in_bar": p_node[:, 0].copy(),
        "P_out_bar": p_node[:, -1].copy(),
        "m_in_inst_kg_s": np.full(n, spec.m_ss_kg_s, dtype=np.float64),
        "m_out_inst_kg_s": np.full(n, spec.m_ss_kg_s, dtype=np.float64),
        "T_in_inst_K": t_node[:, 0].copy(),
        "T_out_inst_K": t_node[:, -1].copy(),
        "m_in_quad_kg_s": np.full(n, spec.m_ss_kg_s, dtype=np.float64),
        "m_out_quad_kg_s": np.full(n, spec.m_ss_kg_s, dtype=np.float64),
        "T_in_quad_K": t_node[:, 0].copy(),
        "T_out_quad_K": t_node[:, -1].copy(),
        "P_in_quad_bar": p_node[:, 0].copy(),
        "P_out_quad_bar": p_node[:, -1].copy(),
        "P_node_bar": p_node,
        "F_seg_kg_s": f_seg,
        "T_node_K": t_node,
        "linepack_eos_kg": lp,
        "linepack_baro_kg": lp,
        "linepack_flow_kg": lp,
        "m_steady_ref_kg": lp,
        "recovery_95_flag": np.ones(n, dtype=bool),
    }


def test_pool_io_schema_hive_views_unnest_and_sealing(tmp_path: Path):
    """End-to-end verification of `pool_io.py` against SPEC-DG-V4.1 §6."""
    sim_hash_before = hashlib.sha256(LIVE_SIM_JSON.read_bytes()).hexdigest()
    pool_dir = tmp_path / "physics_pool"

    # Sample 8 Sobol draws (2^3 = 8), mark 1 as rejected to verify rejection ledgers
    specs = sample_sobol_campaign(
        campaign_id="cmp_io_test",
        sobol_exponent_m=3,
        master_seed=20261204,
    )
    results = [_make_dummy_traj_record(s, accepted=(i != 7)) for i, s in enumerate(specs)]

    summary = write_campaign_pool(
        pool_dir,
        "cmp_io_test",
        specs,
        results,
        engine_git_sha="abc1234",
        pvt_sha256="deadbeef" * 8,
        config_resolved={"campaign_id": "cmp_io_test"},
        shard_scenarios_per_file=2,
        row_group_size=961,
    )
    assert summary["n_accepted"] == 7
    assert summary["n_rejected"] == 1

    # Verify Hive partitioning, FixedSizeList schema, BYTE_STREAM_SPLIT + ZSTD, and footer metadata
    cdir = pool_dir / "campaigns" / "cmp_io_test"
    part_files = sorted((cdir / "trajectories").rglob("part-*.parquet"))
    assert len(part_files) >= 1
    pf = pq.ParquetFile(part_files[0])
    schema = pf.schema_arrow
    for req_key in REQUIRED_FOOTER_METADATA_KEYS:
        assert req_key in schema.metadata, f"Missing metadata key {req_key}"
    assert schema.metadata[b"sml.schema_id"] == TRAJECTORY_SCHEMA_ID.encode()
    assert schema.metadata[b"sml.cadence_s"] == b"900"
    assert schema.metadata[b"sml.quadrature"] == b"gauss_legendre_16pt"
    assert schema.metadata[b"sml.cap_policy"] == b"inlet"
    assert pa.types.is_fixed_size_list(schema.field("P_node_bar").type)
    assert schema.field("P_node_bar").type.list_size == 40
    assert schema.field("F_seg_kg_s").type.list_size == 39
    assert schema.field("T_node_K").type.list_size == 40
    assert pf.metadata.row_group(0).num_rows == 961

    # Verify BYTE_STREAM_SPLIT & ZSTD on float64 scalar and list leaf columns
    col_encodings = {
        pf.metadata.row_group(0).column(i).path_in_schema: (
            pf.metadata.row_group(0).column(i).encodings,
            pf.metadata.row_group(0).column(i).compression,
        )
        for i in range(pf.metadata.num_columns)
    }
    assert "BYTE_STREAM_SPLIT" in col_encodings["P_in_bar"][0]
    assert col_encodings["P_in_bar"][1] == "ZSTD"
    assert "BYTE_STREAM_SPLIT" in col_encodings["P_node_bar.list.element"][0]
    assert "BYTE_STREAM_SPLIT" in col_encodings["F_seg_kg_s.list.element"][0]
    assert "BYTE_STREAM_SPLIT" in col_encodings["T_node_K.list.element"][0]

    # Verify %02d zero-padded unnesting helper
    rg0 = read_scenario_trajectory(part_files[0], row_group_idx=0)
    flat_df = unnest_trajectory_table(rg0)
    assert "P_node_00" in flat_df.columns and "P_node_39" in flat_df.columns
    assert "F_seg_00" in flat_df.columns and "F_seg_38" in flat_df.columns
    assert "T_node_00" in flat_df.columns and "T_node_39" in flat_df.columns
    assert "P_node_0" not in flat_df.columns and "F_seg_0" not in flat_df.columns

    # Write physically isolated OOD pack outside campaigns/
    ood_spec = specs[0]
    ood_spec_copy = pickle.loads(pickle.dumps(ood_spec))
    ood_spec_copy.scenario_id = "ood_v4_0_amplitude__s0000"
    ood_spec_copy.campaign_id = "ood_v4_0_amplitude"
    ood_spec_copy.is_ood = True
    ood_spec_copy.ood_pack_name = "ood_v4_0_amplitude"
    ood_spec_copy.split = "ood_v4_0_amplitude"
    write_ood_pack(
        pool_dir,
        "ood_v4_0_amplitude",
        [ood_spec_copy],
        [_make_dummy_traj_record(ood_spec_copy, accepted=True)],
        engine_git_sha="abc1234",
        pvt_sha256="deadbeef" * 8,
    )
    # Training glob under campaigns/ MUST NEVER match OOD packs
    train_glob = list((pool_dir / "campaigns").glob("*/trajectories/split=train/*.parquet"))
    assert all("ood_v4_0_amplitude" not in str(p) for p in train_glob)
    assert (pool_dir / "ood_packs" / "ood_v4_0_amplitude" / "manifest.parquet").exists()

    # Registry cursor tracking & view resolution
    update_pool_registry(
        pool_dir,
        campaign_entry={"campaign_id": "cmp_io_test", "n_accepted": 7},
        ood_entry={"pack_name": "ood_v4_0_amplitude", "n_accepted": 1},
        sobol_cursor=8,
    )
    assert get_sobol_cursor(pool_dir) == 8
    reg = load_pool_registry(pool_dir)
    assert len(reg["campaigns"]) == 1 and "ood_v4_0_amplitude" in reg["ood_packs"]
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        update_pool_registry(pool_dir, sobol_cursor=4)

    write_view(
        pool_dir,
        "pool-test-v4.1",
        campaigns=["cmp_io_test"],
        ood_packs=["ood_v4_0_amplitude"],
    )
    view = resolve_view(pool_dir, "pool-test-v4.1")
    assert len(view.manifest_df) == 7
    assert len(view.rejection_df) == 1
    assert len(view.ood_manifests["ood_v4_0_amplitude"]) == 1
    assert len(view.all_manifest_df) == 8

    streamed = list(iter_view_trajectories(pool_dir, "pool-test-v4.1", include_ood=True))
    assert len(streamed) == 8
    first_row, first_traj = streamed[0]
    assert first_traj["P_node_bar"].shape == (961, 40)
    assert first_traj["F_seg_kg_s"].shape == (961, 39)
    assert first_traj["T_node_K"].shape == (961, 40)

    # Campaign read-only sealing (`chmod -R a-w`) and restoration for pytest cleanup
    assert not is_sealed(cdir)
    seal_campaign(cdir)
    assert is_sealed(cdir)
    try:
        # Restore write bits so pytest's tmp_path cleanup succeeds cleanly
        for dp, dnames, fnames in os.walk(cdir):
            os.chmod(dp, os.stat(dp).st_mode | stat.S_IWUSR)
            for name in dnames + fnames:
                p = Path(dp) / name
                os.chmod(p, p.stat().st_mode | stat.S_IWUSR)
    finally:
        assert hashlib.sha256(LIVE_SIM_JSON.read_bytes()).hexdigest() == sim_hash_before

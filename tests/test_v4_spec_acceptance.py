"""
Quantitative Acceptance Test Suite for the v4 Engine & GUI Technical Specification.

Implements ALL 7 mandatory Section 4 tests:
1. test_endpoint_half_volume_conservation
2. test_pvt_archive_zero_nans_and_dome_friction
3. test_rk45_vs_sparse_bdf_equivalence
4. test_geo_kc_calibration_barg_and_reciprocal
5. test_twoscale_thermal_statistics_and_bounds
6. test_kalman_thermal_causality_and_coverage
7. test_gui_offscreen_thermal_and_solver_modes

Safety invariants:
- Never mutates `configs/simulation_config.json` or shipped `data/` / `lookup_tables/` files.
- Uses a safe module-scoped `QApplication.instance() or QApplication([])`.
- Writes any temporary HTML, JSON, or CSV outputs strictly inside `tmp_path`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import cumulative_trapezoid

from engine.data_structures import (
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
    SimulationConfig,
)
from engine.friction import (
    compute_haaland_vectorized,
    create_friction_factor_function,
    haaland_friction_factor,
)
from engine.geo_kc_calibration import run_geo_calibration_gui
from engine.properties import (
    audit_elevation_survey,
    create_property_functions_from_npz,
    temperature_profile,
)
from engine.PVT_lookup import (
    GasPropertyTableGenerator,
    LookupTableConfig as PureLookupTableConfig,
)
from engine.PVT_lookup_multicomponent import (
    LookupTableConfig as MixLookupTableConfig,
    MultiComponentGasPropertyTableGenerator,
)
from engine.pvt_helpers import (
    ATMOSPHERIC_PRESSURE_BAR,
    compute_density,
    load_density_interpolator,
)
from engine.simulation import run_pipeline_simulation
from engine.thermal_model import (
    KalmanThermalForecaster,
    TwoScaleThermalConfig,
    TwoScaleThermalModel,
    evaluate_kalman_oos,
    evaluate_thermal_ensemble_stats,
)
from engine.transient_kernels import (
    compute_line_pack_kernel,
    compute_node_volumes,
    create_capacitance_function,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG_JSON = REPO_ROOT / "configs" / "simulation_config.json"
SHIPPED_NPZ = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
ELEVATION_CSV = REPO_ROOT / "data" / "BV_x_z.csv"
TRANSIENT_CSV = REPO_ROOT / "data" / "TRANSIENT.csv"

KBA_HRM_LENGTH_M = 450_085.0
KBA_HRM_DIAMETER_M = 1.2192
KBA_HRM_ROUGHNESS_M = 7.47e-5
KBA_P_INLET_PA = (70.05 + 1.01325) * 1e5
HRM_P_OUTLET_PA = (64.77 + 1.01325) * 1e5
KBA_T_INLET_K = 319.15
HRM_T_OUTLET_K = 291.01


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def guard_shared_repo_files():
    """Assert shared configs and lookup tables are never mutated by acceptance tests."""
    before_cfg = _sha256(SIM_CONFIG_JSON)
    before_npz = _sha256(SHIPPED_NPZ)
    yield
    assert _sha256(SIM_CONFIG_JSON) == before_cfg, "configs/simulation_config.json mutated!"
    assert _sha256(SHIPPED_NPZ) == before_npz, "Shipped PVT .npz mutated!"


@pytest.fixture(scope="module")
def qapp():
    """Return process-wide QApplication singleton (creating one offscreen if needed)."""
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_pack_draft_trip_schedules():
    """Canonical 90-hour pack -> draft -> trip boundary flow schedules."""
    inlet_sched = {
        "times_hr": np.array([0.0, 2.0, 8.0, 14.0, 90.0]),
        "multipliers": np.array([1.0, 1.15, 0.45, 0.25, 0.25]),
        "transition_time": 3600.0,
    }
    outlet_sched = {
        "times_hr": np.array([0.0, 2.0, 8.0, 14.0, 90.0]),
        "multipliers": np.array([1.0, 0.92, 1.35, 1.45, 1.45]),
        "transition_time": 3600.0,
    }
    return inlet_sched, outlet_sched


# ==============================================================================
# Section 4 Test 1: Endpoint Half-Volume Exactness & Integral Mass Conservation
# ==============================================================================


def test_endpoint_half_volume_conservation():
    """
    Verify:
    - |sum_{i=0}^{N-1} V_i - A*L| / (A*L) < 1e-12 across node counts N in {2, 20, 40, 80, 120, 320}.
    - Total geometric volume A*L == 525,453.55 m^3 and endpoint capacitance weights are [0.5, 1, ..., 1, 0.5].
    - Integral mass closure max_t |Delta M(t) - int_0^t (m_in - m_out) dtau| / M(0) <= 5e-5
      under rtol=1e-6, atol=1e-6.
    - Return payload includes 'temperatures' [N, n_t], 'boundary_inlet_flow' [n_t],
      and 'boundary_outlet_flow' [n_t].
    """
    A_exact = np.pi * KBA_HRM_DIAMETER_M**2 / 4.0
    V_exact = A_exact * KBA_HRM_LENGTH_M
    assert V_exact == pytest.approx(525_453.55, abs=0.2)

    for n_nodes in (2, 20, 40, 80, 120, 320):
        pipe_cfg = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=n_nodes,
        )
        V_nodes_prop = pipe_cfg.node_volumes
        V_nodes_fn = compute_node_volumes(pipe_cfg, endpoint_half_volume=True)
        np.testing.assert_allclose(V_nodes_prop, V_nodes_fn, rtol=1e-15, atol=0.0)
        rel_err = abs(float(np.sum(V_nodes_fn)) - V_exact) / V_exact
        assert rel_err < 1.0e-12, f"N={n_nodes}: volume rel error {rel_err:.3e} >= 1e-12"

        # Uniform density linepack kernel exactness (half-cell vs legacy full-cell)
        rho0 = 52.0
        rho_grid = np.full((n_nodes, 2), rho0)
        V_cell = pipe_cfg.area * pipe_cfg.dx
        pack_half = compute_line_pack_kernel(
            np.zeros((n_nodes, 2)), rho_grid, V_cell, endpoint_half_volume=True
        )
        pack_legacy = compute_line_pack_kernel(
            np.zeros((n_nodes, 2)), rho_grid, V_cell, endpoint_half_volume=False
        )
        assert abs(pack_half[0] - rho0 * V_exact) / (rho0 * V_exact) < 1.0e-12
        assert pack_legacy[0] == pytest.approx(rho0 * n_nodes * V_cell, rel=1e-12)

    # Verify create_capacitance_function applies exact 0.5 weights at i=0 and i=N-1
    pipe_40 = PipelineConfig(
        length=KBA_HRM_LENGTH_M,
        diameter=KBA_HRM_DIAMETER_M,
        roughness=KBA_HRM_ROUGHNESS_M,
        elevation_change=0.0,
        n_nodes=40,
    )
    cap_fn = create_capacitance_function(
        pipe_40, lambda p, T: np.full_like(p, 8.0e-6, dtype=float), kc_multiplier=1.0
    )
    C_uniform = cap_fn(np.full(40, 70e5), np.full(40, 300.0))
    assert C_uniform[0] == pytest.approx(0.5 * C_uniform[1], rel=1e-13)
    assert C_uniform[-1] == pytest.approx(0.5 * C_uniform[1], rel=1e-13)
    assert float(np.sum(C_uniform)) == pytest.approx(V_exact * 8.0e-6, rel=1e-12)

    # Integral mass closure test over a dynamic 48-hour pack/draft transient at rtol=1e-6, atol=1e-6
    inlet_sched = {
        "times_hr": np.array([0.0, 2.0, 18.0, 32.0, 48.0]),
        "multipliers": np.array([1.0, 1.20, 0.78, 1.08, 1.0]),
        "transition_time": 1800.0,
    }
    outlet_sched = {
        "times_hr": np.array([0.0, 2.0, 18.0, 32.0, 48.0]),
        "multipliers": np.array([1.0, 0.92, 1.18, 0.96, 1.0]),
        "transition_time": 1800.0,
    }
    fluid_cfg = FluidConfig(name="Multi-Component Mixture")
    op_cfg = OperatingConditions(
        mass_flow=113.3,
        p_inlet=KBA_P_INLET_PA,
        p_outlet=HRM_P_OUTLET_PA,
        T_inlet=KBA_T_INLET_K,
        T_outlet=HRM_T_OUTLET_K,
        hrm_trip_pressure=(40.0 + 1.01325) * 1e5,
    )
    sim_cfg = SimulationConfig(
        t_end=48.0 * 3600.0,
        rtol=1.0e-6,
        atol=1.0e-6,
        max_step=300.0,
        method="BDF",
        endpoint_half_volume=True,
    )
    data_cfg = DataFilesConfig(
        pvt_lookup_file=str(SHIPPED_NPZ), elevation_file=str(ELEVATION_CSV)
    )
    res = run_pipeline_simulation(
        pipeline_config=pipe_40,
        fluid_config=fluid_cfg,
        operating_cond=op_cfg,
        sim_config=sim_cfg,
        data_files_config=data_cfg,
        inlet_schedule_override=inlet_sched,
        outlet_schedule_override=outlet_sched,
        fixed_mass_flow=True,
        verbose=False,
    )

    times = res["times"]
    pack = res["line_pack"]
    n_t = times.size
    assert res["temperatures"].shape == (40, n_t)
    assert res["boundary_inlet_flow"].shape == (n_t,)
    assert res["boundary_outlet_flow"].shape == (n_t,)
    assert np.all(np.isfinite(res["temperatures"]))

    net_flow = res["boundary_inlet_flow"] - res["boundary_outlet_flow"]
    cum_net = cumulative_trapezoid(net_flow, times, initial=0.0)
    delta_M = pack - pack[0]
    rel_closure_err = float(np.max(np.abs(delta_M - cum_net)) / pack[0])
    assert rel_closure_err <= 5.0e-5, (
        f"Integral mass closure error {rel_closure_err:.3e} exceeds 5e-5"
    )


# ==============================================================================
# Section 4 Test 2: PVT Archive Zero-NaN & Two-Phase Dome Friction Guard
# ==============================================================================


def test_pvt_archive_zero_nans_and_dome_friction(tmp_path, capsys):
    """
    Verify:
    - 0 NaN/Inf entries across all 4 grids in the shipped 10-component `.npz`.
    - Unconditional EDT repair runs even when `failed_points == 0` in both pure
      and multicomponent generators.
    - Haaland friction f in [0.008, 0.060] at (P=39.4 bar, T=288.0 K, m_dot=50 kg/s).
    - Non-finite viscosity / Reynolds inputs never silently collapse to f = 0 for
      turbulent flow (|m_dot| > 0).
    - No benign fluid_name mismatch warning for shipped multi-component mixture.
    - Non-mutating survey audit flags Station 1 (3744 m vs 37440 m).
    """
    # 1. Shipped NPZ zero NaN / Inf audit across all 4 grids + axes
    with np.load(SHIPPED_NPZ, allow_pickle=True) as npz:
        for axis_key in ("P_grid", "T_grid"):
            arr = npz[axis_key]
            assert np.all(np.isfinite(arr)), f"{axis_key} contains non-finite values"
        for grid_key in ("rho_grid", "drho_dp_grid", "viscosity_grid", "z_factor_grid"):
            grid = npz[grid_key]
            assert grid.ndim == 2
            assert int(np.isnan(grid).sum()) == 0, f"{grid_key} contains NaNs"
            assert int(np.isinf(grid).sum()) == 0, f"{grid_key} contains Infs"
            assert np.all(grid > 0.0), f"{grid_key} contains non-positive values"

    # 2. Unconditional handle_invalid_points() even when failed_points == 0
    pure_gen = GasPropertyTableGenerator(
        PureLookupTableConfig(
            fluid_name="Methane",
            p_min=50.0e5,
            p_max=70.0e5,
            T_min=285.0,
            T_max=320.0,
            nP=3,
            nT=3,
            output_dir=str(tmp_path),
        )
    )
    pure_gen.rho_grid[:] = 50.0
    pure_gen.drho_dp_grid[:] = 8e-6
    pure_gen.viscosity_grid[:] = 1.2e-5
    pure_gen.z_factor_grid[:] = 0.88
    pure_gen.viscosity_grid[1, 1] = np.nan
    pure_gen.drho_dp_grid[0, 2] = np.inf
    pure_gen.failed_points = 0
    repaired_pure = pure_gen.handle_invalid_points()
    assert repaired_pure["viscosity_grid"] == 1
    assert repaired_pure["drho_dp_grid"] == 1
    assert np.all(np.isfinite(pure_gen.viscosity_grid))
    assert np.all(np.isfinite(pure_gen.drho_dp_grid))

    mix_gen = MultiComponentGasPropertyTableGenerator(
        MixLookupTableConfig(
            composition={"Methane": 0.96, "Ethane": 0.04},
            p_min=50.0e5,
            p_max=70.0e5,
            T_min=285.0,
            T_max=320.0,
            nP=3,
            nT=3,
            output_dir=str(tmp_path),
        )
    )
    mix_gen.rho_grid[:] = 50.0
    mix_gen.drho_dp_grid[:] = 8e-6
    mix_gen.viscosity_grid[:] = 1.2e-5
    mix_gen.z_factor_grid[:] = 0.88
    mix_gen.viscosity_grid[0, 0] = np.nan
    mix_gen.z_factor_grid[2, 2] = -np.inf
    mix_gen.failed_points = 0
    repaired_mix = mix_gen.handle_invalid_points()
    assert repaired_mix["viscosity_grid"] == 1
    assert repaired_mix["z_factor_grid"] == 1
    assert np.all(np.isfinite(mix_gen.viscosity_grid))
    assert np.all(np.isfinite(mix_gen.z_factor_grid))

    # 3. Property loader suppresses benign fluid_name mismatch warning for mixture config
    data_cfg = DataFilesConfig(
        pvt_lookup_file=str(SHIPPED_NPZ), elevation_file=str(ELEVATION_CSV)
    )
    fluid_cfg = FluidConfig(name="Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct")
    rho_fn, _, visc_fn = create_property_functions_from_npz(data_cfg, fluid_cfg)
    captured_out = capsys.readouterr().out
    assert "Fluid mismatch" not in captured_out
    fluid_cfg.viscosity_func = visc_fn

    # 4. Two-phase dome point (P=39.4 bar, T=288.0 K, m_dot=50 kg/s) friction check
    pipe_cfg = PipelineConfig(
        length=KBA_HRM_LENGTH_M,
        diameter=KBA_HRM_DIAMETER_M,
        roughness=KBA_HRM_ROUGHNESS_M,
        elevation_change=0.0,
        n_nodes=40,
    )
    fric_fn = create_friction_factor_function(pipe_cfg, fluid_cfg, rho_fn, verbose=False)
    p_dome = 39.4e5
    T_dome = 288.0
    m_dome = 50.0
    assert np.isfinite(visc_fn(p_dome, T_dome)) and visc_fn(p_dome, T_dome) > 0.0
    f_dome = fric_fn(m_dome, p_dome, T_dome)
    assert np.isfinite(f_dome)
    assert 0.008 <= f_dome <= 0.060

    # 5. Non-finite viscosity / Reynolds guards never collapse turbulent flow to f = 0
    for bad_mu in (np.nan, np.inf, -np.inf, 0.0, -1.0e-5):
        bad_fluid = FluidConfig(
            name="BadMu",
            viscosity=None,
            viscosity_func=lambda P, T, val=bad_mu: np.full_like(
                np.atleast_1d(P), val, dtype=float
            ),
        )
        bad_fric = create_friction_factor_function(pipe_cfg, bad_fluid, rho_fn, verbose=False)
        f_bad = bad_fric(m_dome, p_dome, T_dome)
        assert np.isfinite(f_bad) and 0.008 <= f_bad <= 0.060

    eps_D = KBA_HRM_ROUGHNESS_M / KBA_HRM_DIAMETER_M
    assert 0.008 <= haaland_friction_factor(np.nan, eps_D) <= 0.060
    assert 0.008 <= haaland_friction_factor(np.inf, eps_D) <= 0.060
    f_vec_guard = compute_haaland_vectorized(np.array([np.nan, np.inf, 1.0e7]), eps_D)
    assert np.all(np.isfinite(f_vec_guard))
    assert np.all((f_vec_guard >= 0.008) & (f_vec_guard <= 0.060))

    # 6. Survey coordinate audit check (non-mutating)
    audit = audit_elevation_survey()
    assert audit["n_stations"] == 13
    assert audit["is_clean"] is False
    assert any(
        a.get("station_index") == 1 and abs(a.get("csv_x_m", 0.0) - 3744.0) < 1.0
        for a in audit["anomalies"]
    )


# ==============================================================================
# Section 4 Test 3: Explicit RK45 vs. Implicit Sparse BDF Equivalence
# ==============================================================================


@pytest.mark.parametrize("n_nodes", [40, 120])
def test_rk45_vs_sparse_bdf_equivalence(n_nodes: int):
    """
    Verify on a 90-hour pack/draft/trip scenario (N=40 and N=120) that explicit
    `RK45` and sparse-Jacobian `BDF` agree within max |P_RK45 - P_BDF| < 200 Pa (0.002 bar).
    """
    t_end = 90.0 * 3600.0
    inlet_sched, outlet_sched = _make_pack_draft_trip_schedules()
    data_cfg = DataFilesConfig(
        pvt_lookup_file=str(SHIPPED_NPZ), elevation_file=str(ELEVATION_CSV)
    )
    trip_pa = (40.0 + 1.01325) * 1e5

    def _run(method: str) -> dict:
        pipe_cfg = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=n_nodes,
        )
        fluid_cfg = FluidConfig(name="Multi-Component Mixture")
        op_cfg = OperatingConditions(
            mass_flow=113.3,
            p_inlet=KBA_P_INLET_PA,
            p_outlet=HRM_P_OUTLET_PA,
            T_inlet=KBA_T_INLET_K,
            T_outlet=HRM_T_OUTLET_K,
            hrm_trip_pressure=trip_pa,
        )
        sim_cfg = SimulationConfig(
            t_end=t_end,
            rtol=1.0e-6,
            atol=1.0e-1 if method == "BDF" else 1.0e-6,
            max_step=300.0 if method == "BDF" else 60.0,
            method=method,
            endpoint_half_volume=True,
            min_pressure_Pa=trip_pa,
        )
        return run_pipeline_simulation(
            pipeline_config=pipe_cfg,
            fluid_config=fluid_cfg,
            operating_cond=op_cfg,
            sim_config=sim_cfg,
            data_files_config=data_cfg,
            inlet_schedule_override=inlet_sched,
            outlet_schedule_override=outlet_sched,
            fixed_mass_flow=True,
            verbose=False,
        )

    res_rk45 = _run("RK45")
    res_bdf = _run("BDF")

    assert res_rk45["solver_info"]["method"] == "RK45"
    assert res_bdf["solver_info"]["method"] == "BDF"
    assert res_bdf["solver_info"]["njev"] >= 1

    # Compare dense RK45 trajectory against sparse BDF at exact BDF timestamps
    t_rk = res_rk45["times"]
    t_bd = res_bdf["times"]
    assert abs(float(t_rk[-1] - t_bd[-1])) < 120.0
    valid_mask = t_bd <= float(t_rk[-1])
    t_eval = t_bd[valid_mask]
    p_rk_at_bd = np.vstack(
        [np.interp(t_eval, t_rk, res_rk45["pressures"][i]) for i in range(n_nodes)]
    )
    p_bd_vals = res_bdf["pressures"][:, valid_mask]
    max_dp_pa = float(np.max(np.abs(p_rk_at_bd - p_bd_vals)))
    assert max_dp_pa < 200.0, (
        f"N={n_nodes}: max |P_RK45 - P_BDF| = {max_dp_pa:.2f} Pa >= 200 Pa"
    )


# ==============================================================================
# Section 4 Test 4: Gauge-to-Absolute Offset & Reciprocal k_c Calibration
# ==============================================================================


def test_geo_kc_calibration_barg_and_reciprocal(tmp_path):
    """
    Verify:
    - Recovers synthetic (k_c_engine, eps_drift) within < 0.5% relative error
      when fed gauge `barg` inputs.
    - Verifies k_c_engine * k_c_ols == 1.0 +/- 1e-9.
    - Verifies `compute_density(..., unit="barg")` applies the +1.01325 bar offset.
    """
    rho_interp = load_density_interpolator(str(SHIPPED_NPZ))

    # 1. Explicit unit="barg" vs unit="bara" offset check
    p_g = np.array([50.0, 65.0, 72.0])
    t_c = np.array([20.0, 30.0, 45.0])
    rho_barg = compute_density(rho_interp, p_g, t_c, unit="barg")
    rho_bara_shifted = compute_density(
        rho_interp, p_g + ATMOSPHERIC_PRESSURE_BAR, t_c, unit="bara"
    )
    rho_bara_unshifted = compute_density(rho_interp, p_g, t_c, unit="bara")
    np.testing.assert_allclose(rho_barg, rho_bara_shifted, rtol=1e-12, atol=1e-12)
    assert np.all(rho_barg > rho_bara_unshifted)

    # 2. Construct exact synthetic gauge-pressure SCADA archive with known (k_c_engine, eps_drift)
    kc_engine_true = 0.960
    kc_ols_true = 1.0 / kc_engine_true
    eps_drift_true = 1.35  # kg/s in engine frame

    n_hours = 120
    time_hours = np.arange(n_hours, dtype=np.float64)
    dates = pd.date_range("2026-02-06 00:00:00", periods=n_hours, freq="h")

    p_in_barg = 70.0 + 2.5 * np.sin(2.0 * np.pi * time_hours / 48.0) - 0.015 * time_hours
    p_out_barg = 64.5 + 2.0 * np.cos(2.0 * np.pi * time_hours / 36.0) - 0.020 * time_hours
    t_in_c = 46.0 + 3.0 * np.sin(2.0 * np.pi * time_hours / 24.0)
    t_out_c = 18.0 + 1.5 * np.sin(2.0 * np.pi * time_hours / 24.0 - 0.5)

    n_seg = 50
    pipe_area = np.pi / 4.0 * KBA_HRM_DIAMETER_M**2
    dx = KBA_HRM_LENGTH_M / n_seg
    x_centers = np.linspace(dx / 2.0, KBA_HRM_LENGTH_M - dx / 2.0, n_seg)
    s_centers = (x_centers / KBA_HRM_LENGTH_M).reshape(1, -1)

    p_in_abs = (p_in_barg + ATMOSPHERIC_PRESSURE_BAR).reshape(-1, 1)
    p_out_abs = (p_out_barg + ATMOSPHERIC_PRESSURE_BAR).reshape(-1, 1)
    P_grid_bara = np.sqrt(p_in_abs**2 - s_centers * (p_in_abs**2 - p_out_abs**2))
    T_grid_c = temperature_profile(
        x_centers, 0.0, KBA_HRM_LENGTH_M, t_in_c.reshape(-1, 1), t_out_c.reshape(-1, 1)
    )
    rho_grid = compute_density(
        rho_interp, P_grid_bara.ravel(), T_grid_c.ravel(), unit="bara"
    ).reshape(n_hours, n_seg)
    M_th = np.sum(rho_grid * (pipe_area * dx), axis=1)
    delta_M_th = M_th - M_th[0]

    delta_M_dcs_true = kc_engine_true * delta_M_th + 3600.0 * eps_drift_true * time_hours

    q_net = np.zeros(n_hours, dtype=np.float64)
    q_net[0] = (delta_M_dcs_true[1] - delta_M_dcs_true[0]) / 3600.0
    for i in range(1, n_hours):
        q_net[i] = 2.0 * (delta_M_dcs_true[i] - delta_M_dcs_true[i - 1]) / 3600.0 - q_net[i - 1]

    q_out = 115.0 + 4.0 * np.sin(2.0 * np.pi * time_hours / 24.0)
    q_in = q_out + q_net

    df_synth = pd.DataFrame(
        {
            "DATE": dates,
            "INLET Q ": q_in,
            "INLET P": p_in_barg,
            "INLET T": t_in_c,
            "OUTLET Q": q_out,
            "OUTLET P": p_out_barg,
            "OUTLET T": t_out_c,
        }
    )

    tmp_npz = tmp_path / SHIPPED_NPZ.name
    shutil.copy2(SHIPPED_NPZ, tmp_npz)

    res = run_geo_calibration_gui(
        df=df_synth,
        pipeline_config={
            "length": KBA_HRM_LENGTH_M,
            "diameter": KBA_HRM_DIAMETER_M,
            "n_segments": n_seg,
        },
        npz_path=str(tmp_npz),
        pressure_unit="barg",
    )
    cal = res["calibrated"]

    rel_err_kc = abs(cal["k_c_engine"] - kc_engine_true) / kc_engine_true
    rel_err_drift = abs(cal["eps_drift_engine_kg_per_s"] - eps_drift_true) / eps_drift_true
    assert rel_err_kc < 0.005, f"k_c_engine recovery error {rel_err_kc:.4%} >= 0.5%"
    assert rel_err_drift < 0.005, f"eps_drift recovery error {rel_err_drift:.4%} >= 0.5%"
    assert abs(cal["k_c_engine"] * cal["k_c_ols"] - 1.0) <= 1.0e-9
    assert abs(cal["k_c_ols"] - kc_ols_true) / kc_ols_true < 0.005
    assert Path(res["html_path"]).is_file()


# ==============================================================================
# Section 4 Test 5: Two-Scale Thermal Statistics, Hold Derivative & Corridor Bounds
# ==============================================================================


def test_twoscale_thermal_statistics_and_bounds():
    """
    Verify across 100 seeded 371-hour draws:
    - 100% strictly inside (T_min, T_max) (discrete knots and continuous spline points).
    - max_{t <= T_hold} |dT/dt| < 1e-10 K/s during steady prefix hold.
    - Ensemble KBA-HRM lag-0 cross-correlation in [0.50, 0.72].
    - Deterministic mode (stochastic_scale=0.0) is seed-invariant.
    """
    model = TwoScaleThermalModel()
    n_draws = 100
    t_hold_hr = 12.0
    ramp_hr = 3.0
    active_start_idx = int(t_hold_hr + ramp_hr)
    t_hold_probe = np.linspace(0.0, t_hold_hr * 3600.0, 25)

    T_in_draws = []
    T_out_draws = []
    max_hold_deriv = 0.0

    # 100 seeded draws: 12h steady hold + 3h C^2 ramp + 371h active horizon
    for seed in range(n_draws):
        cfg = TwoScaleThermalConfig.from_celsius(
            t_end_hr=float(active_start_idx + 371),
            dt_hr=1.0,
            T_in_min_C=35.0,
            T_in_max_C=57.0,
            T_out_min_C=12.0,
            T_out_max_C=25.0,
            start_hour=0.0,
            steady_prefix_hr=t_hold_hr,
            ramp_duration_hr=ramp_hr,
            stochastic_scale=1.0,
            seed=seed,
        )
        traj = model.generate(cfg)

        # Strict open-corridor containment on both hourly knots and mid-interval spline probes
        assert np.all((traj.T_in_K > cfg.T_in_min_K) & (traj.T_in_K < cfg.T_in_max_K))
        assert np.all((traj.T_out_K > cfg.T_out_min_K) & (traj.T_out_K < cfg.T_out_max_K))
        t_mid = traj.t_sec[:-1] + 1800.0
        tin_mid = traj.T_in_func(t_mid)
        tout_mid = traj.T_out_func(t_mid)
        assert np.all((tin_mid > cfg.T_in_min_K) & (tin_mid < cfg.T_in_max_K))
        assert np.all((tout_mid > cfg.T_out_min_K) & (tout_mid < cfg.T_out_max_K))

        # Exact zero derivative during steady prefix hold (analytic + finite difference)
        d_in = np.max(np.abs(traj.T_in_func.derivative(1)(t_hold_probe)))
        d_out = np.max(np.abs(traj.T_out_func.derivative(1)(t_hold_probe)))
        fd_in = np.max(np.abs(np.diff(traj.T_in_func(t_hold_probe)) / np.diff(t_hold_probe)))
        fd_out = np.max(np.abs(np.diff(traj.T_out_func(t_hold_probe)) / np.diff(t_hold_probe)))
        max_hold_deriv = max(max_hold_deriv, float(d_in), float(d_out), float(fd_in), float(fd_out))

        T_in_draws.append(traj.T_in_K[active_start_idx : active_start_idx + 371])
        T_out_draws.append(traj.T_out_K[active_start_idx : active_start_idx + 371])

    assert max_hold_deriv < 1.0e-10, f"Steady-prefix derivative violated: {max_hold_deriv:.3e} K/s"

    stats = evaluate_thermal_ensemble_stats(np.asarray(T_in_draws), np.asarray(T_out_draws))
    corr = stats["lag0_cross_correlation"]
    assert 0.50 <= corr <= 0.72, f"Ensemble KBA-HRM lag-0 correlation {corr:.4f} outside [0.50, 0.72]"

    # Deterministic mode is seed-invariant
    det_a = model.generate(t_end_hr=72.0, stochastic_scale=0.0, seed=1)
    det_b = model.generate(t_end_hr=72.0, stochastic_scale=0.0, seed=99)
    np.testing.assert_allclose(det_a.T_in_K, det_b.T_in_K, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(det_a.T_out_K, det_b.T_out_K, atol=0.0, rtol=0.0)


# ==============================================================================
# Section 4 Test 6: Kalman Thermal Causality & OOS 90% PI Empirical Coverage
# ==============================================================================


def test_kalman_thermal_causality_and_coverage():
    """
    Verify:
    - Mutating future SCADA rows t > t0 alters Kalman forecast T_hat(t0 + tau)
      by identically 0.0 (strict causality for both fixed archive & refit_causal=True).
    - Days 10-15 out-of-sample 90% PI empirical coverage lies in [82%, 98%].
    """
    df = pd.read_csv(TRANSIENT_CSV)
    t0_hr = 120.0

    df_mut = df.copy()
    fut_rows = df_mut.index > int(t0_hr)
    df_mut.loc[fut_rows, "INLET T"] = df_mut.loc[fut_rows, "INLET T"] + 18.0
    df_mut.loc[fut_rows, "OUTLET T"] = df_mut.loc[fut_rows, "OUTLET T"] - 9.5

    forecaster = KalmanThermalForecaster()
    t_dense_fut = np.linspace((t0_hr + 0.5) * 3600.0, 360.0 * 3600.0, 120)

    for refit_flag in (False, True):
        fc_orig = forecaster.forecast_from_dataframe(
            df, t0_hr=t0_hr, refit_causal=refit_flag, temp_unit="C", include_oracle=True
        )
        fc_mut = forecaster.forecast_from_dataframe(
            df_mut, t0_hr=t0_hr, refit_causal=refit_flag, temp_unit="C", include_oracle=True
        )
        assert float(np.max(np.abs(fc_orig.T_in_mean_K - fc_mut.T_in_mean_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_mean_K - fc_mut.T_out_mean_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_in_std_K - fc_mut.T_in_std_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_std_K - fc_mut.T_out_std_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_in_lower_90_K - fc_mut.T_in_lower_90_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_in_upper_90_K - fc_mut.T_in_upper_90_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_lower_90_K - fc_mut.T_out_lower_90_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_upper_90_K - fc_mut.T_out_upper_90_K))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_in_func(t_dense_fut) - fc_mut.T_in_func(t_dense_fut)))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_func(t_dense_fut) - fc_mut.T_out_func(t_dense_fut)))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_in_synoptic_func(t_dense_fut) - fc_mut.T_in_synoptic_func(t_dense_fut)))) == 0.0
        assert float(np.max(np.abs(fc_orig.T_out_synoptic_func(t_dense_fut) - fc_mut.T_out_synoptic_func(t_dense_fut)))) == 0.0

    oos = evaluate_kalman_oos(
        df,
        horizons_hr=(1, 6, 24, 48, 168),
        target_start_hr=240.0,
        refit_causal=False,
        confidence=0.90,
    )
    for label in ("+1h", "+6h", "+24h", "+48h", "+168h"):
        h_metrics = oos["horizons"][label]
        assert 82.0 <= h_metrics["coverage_in_pct"] <= 98.0, (
            f"KBA {label} 90% PI coverage {h_metrics['coverage_in_pct']:.1f}% outside [82%, 98%]"
        )
        assert 82.0 <= h_metrics["coverage_out_pct"] <= 98.0, (
            f"HRM {label} 90% PI coverage {h_metrics['coverage_out_pct']:.1f}% outside [82%, 98%]"
        )
        assert 82.0 <= h_metrics["coverage_combined_pct"] <= 98.0, (
            f"Combined {label} 90% PI coverage {h_metrics['coverage_combined_pct']:.1f}% outside [82%, 98%]"
        )

    oos_causal = evaluate_kalman_oos(
        df,
        horizons_hr=(1, 6, 24, 48, 168),
        target_start_hr=240.0,
        refit_causal=True,
        confidence=0.90,
    )
    for label in ("+1h", "+6h", "+24h", "+48h", "+168h"):
        c_pct = oos_causal["horizons"][label]["coverage_combined_pct"]
        assert 82.0 <= c_pct <= 98.0, (
            f"Causal-refit combined {label} coverage {c_pct:.1f}% outside [82%, 98%]"
        )


# ==============================================================================
# Section 4 Test 7: Offscreen PyQt6 Thermal Modes, BDF Solver, Export & Trip Key
# ==============================================================================


def test_gui_offscreen_thermal_and_solver_modes(qapp, tmp_path):
    """
    Verify headlessly (`QT_QPA_PLATFORM=offscreen`):
    - Programmatically configures `Diurnal / Two-Scale` mode with sparse `BDF` and
      `pchip_damped_buried`, previews the thermal profile, and runs a short simulation
      through `SimulationThread` without Qt exceptions.
    - Exports simulation telemetry CSVs (including dynamic timestamped temperatures)
      into `tmp_path`.
    - Verifies canonical `outlet_trip_pressure_barg` and legacy `hrm_trip_pressure_barg`
      round-trip + precedence in JSON import/export without touching `configs/simulation_config.json`.
    - Verifies `CSV Look-Ahead Split` preview and DCS CSV validator execute cleanly.
    """
    from PyQt6.QtCore import QDateTime, Qt
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    from GUI.main_window import PipelineSimulatorGUI
    from GUI.threads import SimulationThread

    win = PipelineSimulatorGUI()
    try:
        # 1. Load shipped PVT + elevation assets
        win.load_pvt_file_direct(str(SHIPPED_NPZ))
        win.load_elevation_file_direct(str(ELEVATION_CSV))

        # 2. Configure solver = BDF, thermal_mode = pchip_damped_buried, short 6h horizon, N=12
        win.nodes_input["spinbox"].setValue(12)
        win.p_inlet_input["spinbox"].setValue(70.05)
        win.p_outlet_input["spinbox"].setValue(64.77)
        win.t_inlet_input["spinbox"].setValue(46.0)
        win.t_outlet_input["spinbox"].setValue(17.86)
        win.hrm_trip_pressure_input["spinbox"].setValue(41.25)
        win.max_step_input["spinbox"].setValue(300.0)
        win.set_solver_method("BDF")
        win.set_thermal_mode("pchip_damped_buried")
        assert win.get_solver_method() == "BDF"
        assert win.get_thermal_mode() == "pchip_damped_buried"

        start_dt = datetime(2026, 2, 6, 0, 0, 0)
        end_dt = start_dt + timedelta(hours=6)
        win.start_datetime.setDateTime(
            QDateTime.fromSecsSinceEpoch(int(start_dt.timestamp()), Qt.TimeSpec.LocalTime)
        )
        win.end_datetime.setDateTime(
            QDateTime.fromSecsSinceEpoch(int(end_dt.timestamp()), Qt.TimeSpec.LocalTime)
        )

        # 3. Configure Diurnal / Two-Scale Corridor mode & render offscreen preview
        win.bc_mode_combo.setCurrentIndex(1)  # Multiplier flow schedule
        win.populate_boundary_table(win.inlet_table, [0.0, 2.0, 4.0], [1.0, 0.92, 1.05])
        win.populate_boundary_table(win.outlet_table, [0.0, 3.0], [1.0, 1.04])
        win.set_temp_bc_mode("diurnal")
        assert win.get_temp_bc_mode() == "diurnal"
        win.diurnal_t_in_min.setValue(36.0)
        win.diurnal_t_in_max.setValue(56.0)
        win.diurnal_t_out_min.setValue(12.0)
        win.diurnal_t_out_max.setValue(24.0)
        win.diurnal_start_hour.setValue(6)
        win.diurnal_steady_prefix.setValue(1.0)
        win.diurnal_stochastic_scale.setValue(1.0)
        win.diurnal_seed.setValue(42)

        win.preview_thermal_profile()
        assert win.last_thermal_preview is not None

        # 4. Run SimulationThread synchronously in Diurnal + BDF mode
        cfg = win.get_config_dict()
        assert cfg["method"] == "BDF"
        assert cfg["thermal_mode"] == "pchip_damped_buried"
        assert cfg["thermal_bc"]["mode"] == "diurnal"

        finished_payloads = []
        error_msgs = []
        thread = SimulationThread(cfg)
        thread.finished.connect(finished_payloads.append)
        thread.error.connect(error_msgs.append)
        thread.run()

        assert error_msgs == [], f"SimulationThread failed: {error_msgs}"
        assert len(finished_payloads) == 1
        results = finished_payloads[0]
        assert results["solver_info"]["method"] == "BDF"
        assert results["solver_info"]["thermal_mode"] == "pchip_damped_buried"
        assert results["temperatures"].shape == (12, len(results["times"]))
        assert np.all(np.isfinite(results["pressures"]))
        assert np.all(np.isfinite(results["temperatures"]))
        # Verify dynamic inlet temperature actually varies after steady prefix
        assert float(np.ptp(results["temperatures"][0, :])) > 0.2

        # 5. Export telemetry CSVs cleanly into tmp_path with timestamps enabled
        win.results = results
        win.select_all_exports()
        win.include_timestamps_check.setChecked(True)
        win.convert_units_check.setChecked(True)

        telemetry_dir = tmp_path / "telemetry_export"
        telemetry_dir.mkdir()
        info_calls = []
        crit_calls = []
        with (
            patch.object(QFileDialog, "getExistingDirectory", return_value=str(telemetry_dir)),
            patch.object(QMessageBox, "information", side_effect=lambda *a, **k: info_calls.append(a)),
            patch.object(QMessageBox, "critical", side_effect=lambda *a, **k: crit_calls.append(a)),
            patch.object(QMessageBox, "warning"),
        ):
            win.export_selected_data()

        assert crit_calls == [], f"Telemetry export raised critical error: {crit_calls}"
        assert len(info_calls) == 1
        for fname in (
            "simulation_times.csv",
            "simulation_pressures.csv",
            "simulation_mass_flows.csv",
            "simulation_line_pack.csv",
            "simulation_temperatures.csv",
            "simulation_summary.csv",
        ):
            fpath = telemetry_dir / fname
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing/empty {fname}"

        temp_csv = pd.read_csv(telemetry_dir / "simulation_temperatures.csv")
        assert "DateTime" in temp_csv.columns
        assert "Inlet_Temp_C" in temp_csv.columns and "Outlet_Temp_C" in temp_csv.columns
        assert float(temp_csv["Inlet_Temp_C"].max() - temp_csv["Inlet_Temp_C"].min()) > 0.2

        # 6. JSON config export & import round-trip verifying unified trip keys + solver/thermal settings
        export_json_path = tmp_path / "v4_gui_config.json"
        win.export_paths_only_cb.setChecked(False)
        with (
            patch.object(
                QFileDialog,
                "getSaveFileName",
                return_value=(str(export_json_path), "JSON Files (*.json)"),
            ),
            patch.object(QMessageBox, "information"),
            patch.object(QMessageBox, "critical"),
        ):
            win.export_configuration()

        assert export_json_path.is_file()
        exported = json.loads(export_json_path.read_text(encoding="utf-8"))
        assert exported["outlet_trip_pressure_barg"] == pytest.approx(41.25)
        assert exported["hrm_trip_pressure_barg"] == pytest.approx(41.25)
        assert exported["method"] == "BDF"
        assert exported["thermal_mode"] == "pchip_damped_buried"
        assert exported["thermal_bc"]["mode"] == "diurnal"

        # Scramble GUI state, then import back and confirm exact restoration
        win.hrm_trip_pressure_input["spinbox"].setValue(35.0)
        win.set_solver_method("RK45")
        win.set_thermal_mode("pchip_instant")
        win.set_temp_bc_mode("constant")
        with (
            patch.object(QMessageBox, "information"),
            patch.object(QMessageBox, "critical"),
        ):
            win.import_configuration(str(export_json_path))

        assert win.hrm_trip_pressure_input["spinbox"].value() == pytest.approx(41.25)
        assert win.get_solver_method() == "BDF"
        assert win.get_thermal_mode() == "pchip_damped_buried"
        assert win.get_temp_bc_mode() == "diurnal"

        # Legacy-only hrm_trip_pressure_barg JSON import
        legacy_cfg = dict(exported)
        legacy_cfg.pop("outlet_trip_pressure_barg", None)
        legacy_cfg["hrm_trip_pressure_barg"] = 43.5
        legacy_path = tmp_path / "legacy_trip.json"
        legacy_path.write_text(json.dumps(legacy_cfg), encoding="utf-8")
        with (
            patch.object(QMessageBox, "information"),
            patch.object(QMessageBox, "critical"),
        ):
            win.import_configuration(str(legacy_path))
        assert win.hrm_trip_pressure_input["spinbox"].value() == pytest.approx(43.5)

        # Canonical outlet_trip_pressure_barg takes precedence over stale legacy hrm_trip_pressure_barg
        both_cfg = dict(exported)
        both_cfg["outlet_trip_pressure_barg"] = 44.0
        both_cfg["hrm_trip_pressure_barg"] = 39.0
        both_path = tmp_path / "precedence_trip.json"
        both_path.write_text(json.dumps(both_cfg), encoding="utf-8")
        with (
            patch.object(QMessageBox, "information"),
            patch.object(QMessageBox, "critical"),
        ):
            win.import_configuration(str(both_path))
        assert win.hrm_trip_pressure_input["spinbox"].value() == pytest.approx(44.0)

        # 7. Exercise CSV Look-Ahead Split preview & DCS CSV validator offscreen
        win.set_temp_bc_mode("csv_lookahead")
        win.load_thermal_scada_csv_direct(str(TRANSIENT_CSV))
        win.lookahead_t0_spin.setValue(120.0)
        win.preview_lookahead_thermal_profile()
        assert win.last_thermal_preview is not None

        df_tr = pd.read_csv(TRANSIENT_CSV)
        warnings_clean = win.validate_transient_csv_df(df_tr)
        assert isinstance(warnings_clean, list)
        df_pa = df_tr.copy()
        df_pa["INLET P"] = df_pa["INLET P"] * 1e5
        warnings_pa = win.validate_transient_csv_df(df_pa)
        assert len(warnings_pa) >= 1
    finally:
        if hasattr(win, "status_timer") and win.status_timer is not None:
            win.status_timer.stop()
        win.close()

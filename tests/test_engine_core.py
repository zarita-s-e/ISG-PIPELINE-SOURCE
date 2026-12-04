"""Comprehensive unit and integration tests for core physics engine modules.

Covers:
- engine/data_structures.py
- engine/properties.py
- engine/friction.py
- engine/boundary_conditions.py
- engine/steady_state.py
- engine/transient_kernels.py
- engine/simulation.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from engine.data_structures import (
    BoundaryConditions,
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
    SimulationConfig,
)
from engine.properties import (
    bilinear_interp_2d_uniform,
    create_property_functions_from_npz,
    load_elevation_profile,
    temperature_profile,
)
from engine.friction import (
    compute_haaland_vectorized,
    create_friction_factor_function,
    haaland_friction_factor,
)
from engine.boundary_conditions import (
    create_boundary_conditions_from_schedule,
    create_constant_boundary_condition,
    create_constant_temperature_boundary_condition,
    create_shutoff_boundary_condition,
    create_step_boundary_condition,
    create_temperature_boundary_condition,
)
from engine.steady_state import (
    compute_pressure_profile_marching,
    solve_steady_state,
)
from engine.transient_kernels import (
    compute_line_pack_kernel,
    compute_mass_conservation_derivatives,
    compute_momentum_derivatives,
    create_capacitance_function,
    create_rhs_function,
)
from engine.simulation import (
    build_staggered_jacobian_sparsity,
    compute_line_pack,
    compute_mass_conservation_error,
    run_pipeline_simulation,
    run_transient_simulation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_NPZ = str(
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
ELEVATION_CSV = str(REPO_ROOT / "data" / "BV_x_z.csv")

# KBA-HRM baseline constants (SI)
KBA_HRM_LENGTH_M = 450_085.0
KBA_HRM_DIAMETER_M = 1.2192
KBA_HRM_ROUGHNESS_M = 7.47e-5
KBA_P_INLET_PA = (70.05 + 1.01325) * 1e5   # 7,106,325.0 Pa
HRM_P_OUTLET_PA = (64.77 + 1.01325) * 1e5  # 6,578,325.0 Pa
KBA_T_INLET_K = 319.15                     # 46.0 degC
HRM_T_OUTLET_K = 291.01                    # 17.86 degC


@pytest.fixture(scope="module")
def shipped_pvt_funcs():
    """Load shipped KBA-HRM PVT functions once per module."""
    data_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)
    fluid_cfg = FluidConfig(name="Multi-Component Mixture")
    return create_property_functions_from_npz(data_cfg, fluid_cfg)


# ==============================================================================
# 1. data_structures.py
# ==============================================================================


class TestDataStructures:
    def test_pipeline_config_geometry_properties(self):
        cfg = PipelineConfig(
            length=10_000.0,
            diameter=1.2192,
            roughness=7.47e-5,
            elevation_change=200.0,
            n_nodes=5,
        )
        assert cfg.area == pytest.approx(np.pi * 1.2192**2 / 4.0, rel=1e-12)
        assert cfg.dx == pytest.approx(2_500.0, rel=1e-12)
        assert cfg.dz.shape == (4,)
        np.testing.assert_allclose(cfg.dz, np.full(4, 50.0))

        # Custom dz_array overrides scalar elevation_change
        custom_dz = np.array([10.0, -20.0, 35.0, 5.0])
        cfg.dz_array = custom_dz
        np.testing.assert_array_equal(cfg.dz, custom_dz)

        # Degenerate n_nodes == 1 branch
        single_cfg = PipelineConfig(
            length=500.0, diameter=1.0, roughness=1e-4, elevation_change=10.0, n_nodes=1
        )
        assert single_cfg.dx == pytest.approx(500.0)

    def test_fluid_config_coolprop_properties(self):
        fluid = FluidConfig(name="Methane", viscosity=1.2e-5)
        # Methane molar mass ~ 0.0160428 kg/mol, R_spec ~ 518.28 J/(kg*K)
        assert fluid.molar_mass == pytest.approx(0.0160428, rel=1e-3)
        assert fluid.specific_gas_constant == pytest.approx(8.3144626 / fluid.molar_mass, rel=1e-4)
        assert fluid.viscosity == pytest.approx(1.2e-5)

    def test_operating_simulation_datafiles_and_bc_configs(self):
        op = OperatingConditions(
            mass_flow=113.3,
            p_inlet=KBA_P_INLET_PA,
            p_outlet=HRM_P_OUTLET_PA,
            T_inlet=KBA_T_INLET_K,
            T_outlet=HRM_T_OUTLET_K,
            hrm_trip_pressure=4_101_325.0,
        )
        assert op.hrm_trip_pressure == pytest.approx(4_101_325.0)

        sim = SimulationConfig(t_end=600.0)
        assert sim.rtol == pytest.approx(1e-4)
        assert sim.atol == pytest.approx(1e-4)
        assert sim.max_step == pytest.approx(60.0)
        assert sim.use_lookup_table is True
        assert sim.use_lru_cache is True
        assert sim.lookup_table_points == 2000

        df_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)
        assert Path(df_cfg.pvt_lookup_file).exists()
        assert Path(df_cfg.elevation_file).exists()

        bc = BoundaryConditions(
            inlet_flow_func=lambda t: 100.0,
            outlet_flow_func=lambda t: 98.0,
            Tinlet_func=lambda t: 315.0,
            Toutlet_func=lambda t: 290.0,
        )
        assert bc.inlet_flow_func(10.0) == 100.0
        assert bc.outlet_flow_func(10.0) == 98.0
        assert bc.Tinlet_func(10.0) == 315.0
        assert bc.Toutlet_func(10.0) == 290.0


# ==============================================================================
# 2. properties.py
# ==============================================================================


class TestProperties:
    def test_load_elevation_profile_kba_hrm_and_errors(self, tmp_path):
        raw_df = pd.read_csv(ELEVATION_CSV)
        assert raw_df["x"].iloc[0] == pytest.approx(0.0)
        assert raw_df["x"].iloc[-1] == pytest.approx(KBA_HRM_LENGTH_M)
        assert raw_df["z"].iloc[0] == pytest.approx(462.0)
        assert raw_df["z"].iloc[-1] == pytest.approx(751.0)
        assert np.all(np.diff(raw_df["x"].values) > 0)

        pipe_cfg = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=40,
        )
        data_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)
        dz = load_elevation_profile(data_cfg, pipe_cfg)

        assert dz.shape == (39,)
        z_reconstructed = 462.0 + np.concatenate([[0.0], np.cumsum(dz)])
        assert z_reconstructed[0] == pytest.approx(462.0)
        assert z_reconstructed[-1] == pytest.approx(751.0)
        assert np.sum(dz) == pytest.approx(751.0 - 462.0, abs=1e-9)

        expected_z = np.interp(
            np.linspace(0.0, KBA_HRM_LENGTH_M, 40), raw_df["x"].values, raw_df["z"].values
        )
        np.testing.assert_allclose(dz, np.diff(expected_z), rtol=1e-12, atol=1e-12)

        # Error: missing file
        with pytest.raises(FileNotFoundError):
            load_elevation_profile(
                DataFilesConfig(SHIPPED_NPZ, str(tmp_path / "missing.csv")), pipe_cfg
            )

        # Error: pipeline configured longer than survey coverage
        too_long = PipelineConfig(
            length=KBA_HRM_LENGTH_M + 100.0,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=10,
        )
        with pytest.raises(ValueError, match="only covers"):
            load_elevation_profile(data_cfg, too_long)

        # Error: invalid CSV columns
        bad_csv = tmp_path / "bad_elev.csv"
        bad_csv.write_text("dist,height\n0,100\n1000,120\n", encoding="utf-8")
        with pytest.raises(ValueError, match="must contain 'x' and 'z'"):
            load_elevation_profile(DataFilesConfig(SHIPPED_NPZ, str(bad_csv)), pipe_cfg)

    def test_temperature_profile_pchip_endpoints_and_shape(self):
        x = np.linspace(0.0, KBA_HRM_LENGTH_M, 41)
        T = temperature_profile(x, 0.0, KBA_HRM_LENGTH_M, KBA_T_INLET_K, HRM_T_OUTLET_K)

        assert T.shape == (41,)
        assert T[0] == pytest.approx(KBA_T_INLET_K, abs=1e-12)
        assert T[-1] == pytest.approx(HRM_T_OUTLET_K, abs=1e-12)
        # Cooling pipeline: all temperatures bounded between outlet and inlet
        assert np.all(T <= KBA_T_INLET_K + 1e-9)
        assert np.all(T >= HRM_T_OUTLET_K - 1e-9)
        # Non-linear PCHIP cooling drops > 50% of delta-T by midpoint (shape(0.5) ~ 0.718)
        frac_mid = (T[20] - KBA_T_INLET_K) / (HRM_T_OUTLET_K - KBA_T_INLET_K)
        assert 0.65 < frac_mid < 0.80

        # Isothermal case gives uniform temperature
        T_iso = temperature_profile(x, 0.0, KBA_HRM_LENGTH_M, 300.0, 300.0)
        np.testing.assert_allclose(T_iso, 300.0, atol=1e-12)

    def test_bilinear_interp_2d_uniform_knots_linearity_and_clamping(self):
        P_grid = np.linspace(10.0, 40.0, 4)   # [10, 20, 30, 40], dP = 10
        T_grid = np.linspace(200.0, 300.0, 3) # [200, 250, 300], dT = 50

        # Exact bilinear surface f(P, T) = 2 + 0.5*P - 0.1*T + 0.01*P*T
        PP, TT = np.meshgrid(P_grid, T_grid, indexing="ij")
        grid = np.ascontiguousarray(2.0 + 0.5 * PP - 0.1 * TT + 0.01 * PP * TT, dtype=np.float64)

        # 1) Exact grid knots
        knot_P = PP.ravel()
        knot_T = TT.ravel()
        out_knots = bilinear_interp_2d_uniform(
            knot_P, knot_T, grid, 10.0, 10.0, 4, 200.0, 50.0, 3
        )
        np.testing.assert_allclose(out_knots, grid.ravel(), rtol=1e-13, atol=1e-13)

        # 2) Interior linearity (bilinear interpolation reproduces a bilinear polynomial exactly)
        P_int = np.array([13.7, 25.0, 38.2])
        T_int = np.array([212.5, 275.0, 299.0])
        expected_int = 2.0 + 0.5 * P_int - 0.1 * T_int + 0.01 * P_int * T_int
        out_int = bilinear_interp_2d_uniform(
            P_int, T_int, grid, 10.0, 10.0, 4, 200.0, 50.0, 3
        )
        np.testing.assert_allclose(out_int, expected_int, rtol=1e-13, atol=1e-13)

        # 3) Out-of-bounds clamping (below min and above max on both axes)
        P_oob = np.array([-50.0, 100.0, 25.0, 25.0])
        T_oob = np.array([100.0, 500.0, 150.0, 400.0])
        P_clamped = np.clip(P_oob, 10.0, 40.0)
        T_clamped = np.clip(T_oob, 200.0, 300.0)
        expected_oob = (
            2.0 + 0.5 * P_clamped - 0.1 * T_clamped + 0.01 * P_clamped * T_clamped
        )
        out_oob = bilinear_interp_2d_uniform(
            P_oob, T_oob, grid, 10.0, 10.0, 4, 200.0, 50.0, 3
        )
        np.testing.assert_allclose(out_oob, expected_oob, rtol=1e-13, atol=1e-13)

    def test_create_property_functions_from_npz_operating_range(self, shipped_pvt_funcs, tmp_path):
        rho_func, drho_dp_func, visc_func = shipped_pvt_funcs

        # Normal 60-75 bar operating range across 290-320 K
        P_vec = np.linspace(60e5, 75e5, 6)
        T_vec = np.full_like(P_vec, 305.0)

        rho_vals = rho_func(P_vec, T_vec)
        drho_vals = drho_dp_func(P_vec, T_vec)
        mu_vals = visc_func(P_vec, T_vec)

        assert rho_vals.shape == (6,)
        assert np.all(np.isfinite(rho_vals)) and np.all((rho_vals > 35.0) & (rho_vals < 75.0))
        assert np.all(np.diff(rho_vals) > 0.0)  # Density increases with pressure at fixed T
        assert np.all(np.isfinite(drho_vals)) and np.all(drho_vals > 0.0)
        assert np.all(np.isfinite(mu_vals)) and np.all((mu_vals > 1e-5) & (mu_vals < 2e-5))

        # Scalar invocation returns Python float matching array element
        rho_s = rho_func(70e5, 305.0)
        drho_s = drho_dp_func(70e5, 305.0)
        mu_s = visc_func(70e5, 305.0)
        assert isinstance(rho_s, float)
        assert isinstance(drho_s, float)
        assert isinstance(mu_s, float)

        # Missing NPZ raises FileNotFoundError
        with pytest.raises(FileNotFoundError):
            create_property_functions_from_npz(
                DataFilesConfig(str(tmp_path / "nope.npz"), ELEVATION_CSV),
                FluidConfig(name="Methane"),
            )


# ==============================================================================
# 3. friction.py
# ==============================================================================


class TestFriction:
    def test_laminar_ultralow_and_turbulent_haaland_kernels(self):
        eps_D = 7.47e-5 / 1.2192

        # Laminar (Re < 2300) -> 64 / Re
        assert haaland_friction_factor(1000.0, eps_D) == pytest.approx(0.064, rel=1e-12)
        assert haaland_friction_factor(500.0, 1e-2) == pytest.approx(64.0 / 500.0, rel=1e-12)

        # Vectorized: ultra-low Re < 1e-3 floor -> 0.0, laminar -> 64/Re, turbulent -> Haaland,
        # non-finite Re -> fully-rough turbulent Haaland fallback (never silently 0.0)
        Re_arr = np.array([0.0, 5e-4, 1000.0, 1.0e7, np.nan])
        f_vec = compute_haaland_vectorized(Re_arr, eps_D)

        assert f_vec[0] == 0.0
        assert f_vec[1] == 0.0
        assert f_vec[2] == pytest.approx(0.064, rel=1e-12)
        expected_turb = (-1.8 * np.log10((eps_D / 3.7) ** 1.11 + 6.9 / 1.0e7 + 1e-30)) ** (-2)
        expected_rough = (-1.8 * np.log10((eps_D / 3.7) ** 1.11 + 1e-30)) ** (-2)
        assert f_vec[3] == pytest.approx(expected_turb, rel=1e-12)
        assert f_vec[4] == pytest.approx(expected_rough, rel=1e-12)
        assert haaland_friction_factor(1.0e7, eps_D) == pytest.approx(expected_turb, rel=1e-12)

    def test_friction_factory_roughness_multiplier_and_vector_shape(self, shipped_pvt_funcs):
        rho_func, _, visc_func = shipped_pvt_funcs
        n_nodes = 25
        pipe_cfg = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=n_nodes,
        )
        fluid_cfg = FluidConfig(name="Multi-Component Mixture", viscosity_func=visc_func)

        f_base = create_friction_factor_function(
            pipe_cfg, fluid_cfg, rho_func, verbose=False, roughness_multiplier=1.0
        )
        f_rough = create_friction_factor_function(
            pipe_cfg, fluid_cfg, rho_func, verbose=False, roughness_multiplier=2.5
        )

        # Segment arrays of length N - 1
        m_seg = np.full(n_nodes - 1, 113.3)
        p_seg = np.linspace(KBA_P_INLET_PA, HRM_P_OUTLET_PA, n_nodes - 1)
        T_seg = np.linspace(KBA_T_INLET_K, HRM_T_OUTLET_K, n_nodes - 1)

        vals_base = f_base(m_seg, p_seg, T_seg)
        vals_rough = f_rough(m_seg, p_seg, T_seg)

        assert vals_base.shape == (n_nodes - 1,)
        assert vals_rough.shape == (n_nodes - 1,)
        assert np.all(vals_rough > vals_base)
        # Symmetry with respect to flow reversal
        np.testing.assert_allclose(f_base(-m_seg, p_seg, T_seg), vals_base, rtol=1e-13)

        # Constant viscosity fallback & scalar output
        fluid_const = FluidConfig(name="Methane", viscosity=1.3e-5)
        f_const = create_friction_factor_function(pipe_cfg, fluid_const, rho_func, verbose=False)
        f_scalar = f_const(113.3, 70e5, 300.0)
        assert isinstance(f_scalar, float)
        assert 0.008 < f_scalar < 0.025


# ==============================================================================
# 4. boundary_conditions.py
# ==============================================================================


class TestBoundaryConditions:
    def test_step_and_temperature_ramp_interpolation_and_clamping(self):
        # Ramp from 0.8 * 100 = 80 kg/s to 1.2 * 100 = 120 kg/s starting at t = 1h over 600s
        bc = create_step_boundary_condition(
            base_value=100.0,
            schedule_times_hr=np.array([0.0, 1.0]),
            schedule_multipliers=np.array([0.8, 1.2]),
            transition_time=600.0,
            bc_type="inlet",
        )
        # Clamping before t=0 and flat hold before ramp start (t=3600s)
        assert bc(-500.0) == pytest.approx(80.0)
        assert bc(0.0) == pytest.approx(80.0)
        assert bc(3600.0) == pytest.approx(80.0)
        # Exact linear ramp at 25%, 50%, 75%
        assert bc(3750.0) == pytest.approx(90.0)
        assert bc(3900.0) == pytest.approx(100.0)
        assert bc(4050.0) == pytest.approx(110.0)
        # End of ramp & far-future clamping
        assert bc(4200.0) == pytest.approx(120.0)
        assert bc(1.0e7) == pytest.approx(120.0)

        # Temperature ramp with per-step transition array
        t_bc = create_temperature_boundary_condition(
            schedule_times_hr=np.array([0.0, 0.5]),
            schedule_values=np.array([300.0, 320.0]),
            transition_time=np.array([100.0, 400.0]),
            bc_type="inlet_temp",
        )
        assert t_bc(-10.0) == pytest.approx(300.0)
        assert t_bc(1800.0) == pytest.approx(300.0)
        assert t_bc(2000.0) == pytest.approx(310.0)
        assert t_bc(2200.0) == pytest.approx(320.0)
        assert t_bc(50000.0) == pytest.approx(320.0)

    def test_constant_shutoff_and_schedule_aggregator(self):
        c_flow = create_constant_boundary_condition(113.3, "inlet")
        c_temp = create_constant_temperature_boundary_condition(319.15, "inlet_temp")
        shutoff = create_shutoff_boundary_condition(shutoff_time=120.0, initial_value=113.3)

        assert c_flow(0.0) == pytest.approx(113.3)
        assert c_flow(9999.0) == pytest.approx(113.3)
        assert c_temp(500.0) == pytest.approx(319.15)
        assert shutoff(119.9) == pytest.approx(113.3)
        assert shutoff(120.0) == pytest.approx(0.0)
        assert shutoff(500.0) == pytest.approx(0.0)

        agg = create_boundary_conditions_from_schedule(
            base_mass_flow=100.0,
            T_inlet_base=315.0,
            T_outlet_base=290.0,
            inlet_schedule={
                "times_hr": np.array([0.0, 1.0]),
                "multipliers": np.array([1.0, 0.5]),
                "transition_time": 100.0,
            },
            outlet_schedule=None,
            inlet_temp_schedule=None,
            outlet_temp_schedule=None,
        )
        assert agg.inlet_flow_func(0.0) == pytest.approx(100.0)
        assert agg.inlet_flow_func(3650.0) == pytest.approx(75.0)
        assert agg.inlet_flow_func(3700.0) == pytest.approx(50.0)
        assert agg.outlet_flow_func(5000.0) == pytest.approx(100.0)
        assert agg.Tinlet_func(5000.0) == pytest.approx(315.0)
        assert agg.Toutlet_func(5000.0) == pytest.approx(290.0)


# ==============================================================================
# 5. steady_state.py
# ==============================================================================


class TestSteadyState:
    def test_kba_hrm_bvp_and_fixed_flow_modes(self, shipped_pvt_funcs):
        rho_func, _, visc_func = shipped_pvt_funcs

        pipe_cfg = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=15,
        )
        data_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)
        pipe_cfg.dz_array = load_elevation_profile(data_cfg, pipe_cfg)
        fluid_cfg = FluidConfig(name="Multi-Component Mixture", viscosity_func=visc_func)
        friction_func = create_friction_factor_function(pipe_cfg, fluid_cfg, rho_func, verbose=False)

        # 1) BVP mode on shipped KBA-HRM operating point (70.05 barg -> 64.77 barg => ~113.3 kg/s)
        op_bvp = OperatingConditions(
            mass_flow=100.0,
            p_inlet=KBA_P_INLET_PA,
            p_outlet=HRM_P_OUTLET_PA,
            T_inlet=KBA_T_INLET_K,
            T_outlet=HRM_T_OUTLET_K,
        )
        p_bvp = solve_steady_state(
            pipe_cfg, fluid_cfg, op_bvp, rho_func, friction_func, fixed_mass_flow=False
        )
        assert p_bvp.shape == (15,)
        assert p_bvp[0] == pytest.approx(KBA_P_INLET_PA, abs=1e-6)
        assert p_bvp[-1] == pytest.approx(HRM_P_OUTLET_PA, abs=5.0)
        assert op_bvp.mass_flow == pytest.approx(113.30, abs=0.25)

        # Also verify BVP at higher inlet pressure (72.0 barg -> 64.77 barg yields larger flow)
        pipe_coarse = PipelineConfig(
            length=KBA_HRM_LENGTH_M,
            diameter=KBA_HRM_DIAMETER_M,
            roughness=KBA_HRM_ROUGHNESS_M,
            elevation_change=0.0,
            n_nodes=10,
        )
        pipe_coarse.dz_array = load_elevation_profile(data_cfg, pipe_coarse)
        f_coarse = create_friction_factor_function(pipe_coarse, fluid_cfg, rho_func, verbose=False)
        op_72 = OperatingConditions(
            mass_flow=100.0,
            p_inlet=(72.0 + 1.01325) * 1e5,
            p_outlet=HRM_P_OUTLET_PA,
            T_inlet=KBA_T_INLET_K,
            T_outlet=HRM_T_OUTLET_K,
        )
        p_72 = solve_steady_state(
            pipe_coarse, fluid_cfg, op_72, rho_func, f_coarse, fixed_mass_flow=False
        )
        assert p_72[-1] == pytest.approx(HRM_P_OUTLET_PA, abs=5.0)
        assert op_72.mass_flow > op_bvp.mass_flow + 10.0

        # 2) Fixed-flow mode using solved BVP mass flow reproduces p_bvp identically
        op_fixed = OperatingConditions(
            mass_flow=op_bvp.mass_flow,
            p_inlet=KBA_P_INLET_PA,
            p_outlet=0.0,
            T_inlet=KBA_T_INLET_K,
            T_outlet=HRM_T_OUTLET_K,
        )
        p_fixed = solve_steady_state(
            pipe_cfg, fluid_cfg, op_fixed, rho_func, friction_func, fixed_mass_flow=True
        )
        np.testing.assert_allclose(p_fixed, p_bvp, rtol=1e-7, atol=1.0)
        assert op_fixed.p_outlet == pytest.approx(HRM_P_OUTLET_PA, abs=5.0)

    def test_spatial_pressure_drop_and_hydrostatic_consistency(self, shipped_pvt_funcs):
        rho_func, _, visc_func = shipped_pvt_funcs
        fluid_cfg = FluidConfig(name="Multi-Component Mixture", viscosity_func=visc_func)

        # Horizontal pipe with forward flow -> strictly monotonically decreasing pressure
        flat_cfg = PipelineConfig(
            length=100_000.0, diameter=1.2192, roughness=7.47e-5, elevation_change=0.0, n_nodes=21
        )
        f_flat = create_friction_factor_function(flat_cfg, fluid_cfg, rho_func, verbose=False)
        op_flat = OperatingConditions(
            mass_flow=120.0, p_inlet=70e5, p_outlet=65e5, T_inlet=305.0, T_outlet=305.0
        )
        p_flat = solve_steady_state(
            flat_cfg, fluid_cfg, op_flat, rho_func, f_flat, fixed_mass_flow=True
        )
        assert np.all(np.diff(p_flat) < 0.0)

        # Zero mass flow on uphill pipe -> pure hydrostatic head dP = -rho * g * dz
        uphill_cfg = PipelineConfig(
            length=50_000.0, diameter=1.2192, roughness=7.47e-5, elevation_change=300.0, n_nodes=11
        )
        f_up = create_friction_factor_function(uphill_cfg, fluid_cfg, rho_func, verbose=False)
        op_zero = OperatingConditions(
            mass_flow=0.0, p_inlet=70e5, p_outlet=70e5, T_inlet=300.0, T_outlet=300.0
        )
        p_hydro = solve_steady_state(
            uphill_cfg, fluid_cfg, op_zero, rho_func, f_up, fixed_mass_flow=True
        )
        assert np.all(np.diff(p_hydro) < 0.0)
        rho_mid = rho_func(0.5 * (p_hydro[0] + p_hydro[-1]), 300.0)
        expected_dp = -rho_mid * 9.80665 * 300.0
        assert (p_hydro[-1] - p_hydro[0]) == pytest.approx(expected_dp, rel=5e-3)

        # Direct test of Numba marching kernel
        p_march = compute_pressure_profile_marching(
            p_in=70e5,
            m_try=0.0,
            T_nodes_ss=np.full(5, 300.0),
            dz_array=np.full(4, 25.0),
            rho_values=np.full(4, 50.0),
            f_values=np.full(4, 0.01),
            A=flat_cfg.area,
            D=flat_cfg.diameter,
            dx=1000.0,
            g=9.80665,
        )
        assert p_march[-1] - p_march[0] == pytest.approx(-50.0 * 9.80665 * 100.0, rel=1e-12)


# ==============================================================================
# 6. transient_kernels.py & simulation.py
# ==============================================================================


class TestTransientAndSimulation:
    def _base_configs(self, n_nodes: int = 25, t_end: float = 600.0):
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
        )
        sim_cfg = SimulationConfig(t_end=t_end, rtol=1e-5, atol=1e-5, max_step=30.0)
        data_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)
        return pipe_cfg, fluid_cfg, op_cfg, sim_cfg, data_cfg

    def test_low_level_kernels_and_jacobian_sparsity(self, shipped_pvt_funcs):
        _, drho_dp_func, _ = shipped_pvt_funcs
        pipe_cfg, _, _, _, _ = self._base_configs(n_nodes=6)

        # Balanced inflows/outflows produce identically zero dP/dt
        p = np.linspace(70e5, 65e5, 6)
        m = np.full(5, 100.0)
        T = np.full(6, 300.0)
        cap_fn = create_capacitance_function(pipe_cfg, drho_dp_func, kc_multiplier=1.0)
        C = cap_fn(p, T)
        dpdt_zero = compute_mass_conservation_derivatives(p, m, 100.0, 100.0, T, C)
        np.testing.assert_allclose(dpdt_zero, 0.0, atol=1e-15)

        # Positive inlet imbalance raises dP[0]/dt > 0
        dpdt_in = compute_mass_conservation_derivatives(p, m, 120.0, 100.0, T, C)
        assert dpdt_in[0] == pytest.approx(20.0 / C[0], rel=1e-12)
        np.testing.assert_allclose(dpdt_in[1:], 0.0, atol=1e-15)

        # Momentum kernel: balanced pressure gradient vs gravity at zero flow gives dm/dt == 0
        rho_seg = np.full(5, 50.0)
        f_seg = np.full(5, 0.012)
        dz_seg = np.full(5, 10.0)
        p_bal = 70e5 - np.arange(6) * (50.0 * 9.80665 * 10.0)
        dmdt_bal = compute_momentum_derivatives(
            p_bal, np.zeros(5), T, rho_seg, f_seg, dz_seg, pipe_cfg.area, pipe_cfg.diameter, pipe_cfg.dx
        )
        np.testing.assert_allclose(dmdt_bal, 0.0, atol=1e-9)

        # Parallel line pack kernel: default half-cell endpoints sum weights to (N - 1) = 5.0;
        # legacy endpoint_half_volume=False sums weights to N = 6.0
        rho_grid = np.full((6, 4), 50.0)
        pack_half = compute_line_pack_kernel(np.zeros((6, 4)), rho_grid, 100.0)
        np.testing.assert_allclose(pack_half, 5.0 * 50.0 * 100.0)
        pack_legacy = compute_line_pack_kernel(
            np.zeros((6, 4)), rho_grid, 100.0, endpoint_half_volume=False
        )
        np.testing.assert_allclose(pack_legacy, 6.0 * 50.0 * 100.0)

        # Sparse Jacobian structure
        J = build_staggered_jacobian_sparsity(6)
        assert J.shape == (11, 11)
        assert J[0, 0] == 1 and J[0, 6] == 1

    def test_steady_hold_invariance(self):
        pipe_cfg, fluid_cfg, op_cfg, sim_cfg, data_cfg = self._base_configs(n_nodes=15, t_end=600.0)
        const_sched = {
            "times_hr": np.array([0.0, 1.0]),
            "multipliers": np.array([1.0, 1.0]),
            "transition_time": 60.0,
        }
        res = run_pipeline_simulation(
            pipeline_config=pipe_cfg,
            fluid_config=fluid_cfg,
            operating_cond=op_cfg,
            sim_config=sim_cfg,
            data_files_config=data_cfg,
            inlet_schedule_override=const_sched,
            outlet_schedule_override=const_sched,
            verbose=False,
        )

        p_sol = res["pressures"]
        m_sol = res["mass_flows"]
        pack = res["line_pack"]

        assert p_sol.shape[0] == 15
        assert m_sol.shape[0] == 14
        assert res["times"][-1] == pytest.approx(600.0)
        # Steady-state profile and linepack remain invariant
        assert np.max(np.abs(p_sol - p_sol[:, [0]])) < 25.0
        assert np.max(np.abs(m_sol - op_cfg.mass_flow)) < 0.02
        assert np.max(np.abs(pack - pack[0])) < 1.0
        assert res["conservation"]["mean_abs_error"] < 0.05

    def test_inlet_ramp_response_and_mass_balance(self):
        pipe_cfg, fluid_cfg, op_cfg, sim_cfg, data_cfg = self._base_configs(n_nodes=25, t_end=600.0)
        # Ramp inlet flow up by +30% over first 300s while holding outlet constant
        inlet_ramp = {
            "times_hr": np.array([0.0, 1e-4]),
            "multipliers": np.array([1.0, 1.3]),
            "transition_time": 300.0,
        }
        outlet_hold = {
            "times_hr": np.array([0.0, 1.0]),
            "multipliers": np.array([1.0, 1.0]),
            "transition_time": 300.0,
        }
        progress_marks = []
        res = run_pipeline_simulation(
            pipeline_config=pipe_cfg,
            fluid_config=fluid_cfg,
            operating_cond=op_cfg,
            sim_config=sim_cfg,
            data_files_config=data_cfg,
            inlet_schedule_override=inlet_ramp,
            outlet_schedule_override=outlet_hold,
            verbose=False,
            progress_callback=progress_marks.append,
            fixed_mass_flow=True,
        )

        # Inlet pressure and total inventory must rise
        assert res["pressures"][0, -1] > res["pressures"][0, 0] + 1_000.0
        delta_pack = res["line_pack"][-1] - res["line_pack"][0]
        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        integrated_net = trapz_fn(res["conservation"]["net_flow"], res["times"])
        assert delta_pack > 5_000.0
        assert delta_pack == pytest.approx(integrated_net, rel=0.05)
        assert progress_marks[-1] == pytest.approx(100.0)

    @pytest.mark.parametrize("policy", ["inlet", "outlet", "split"])
    def test_drift_info_modes(self, policy):
        pipe_cfg, fluid_cfg, op_cfg, sim_cfg, data_cfg = self._base_configs(n_nodes=20, t_end=400.0)
        const_sched = {
            "times_hr": np.array([0.0, 1.0]),
            "multipliers": np.array([1.0, 1.0]),
            "transition_time": 60.0,
        }
        eps = 2.0  # kg/s positive drift correction
        res = run_pipeline_simulation(
            pipeline_config=pipe_cfg,
            fluid_config=fluid_cfg,
            operating_cond=op_cfg,
            sim_config=sim_cfg,
            data_files_config=data_cfg,
            inlet_schedule_override=const_sched,
            outlet_schedule_override=const_sched,
            drift_info={"enabled": True, "value": eps, "policy": policy},
            verbose=False,
            fixed_mass_flow=True,
        )

        m_ss = res["config"]["operating"].mass_flow
        bc = res["boundaries"]
        m_in = bc.inlet_flow_func(100.0)
        m_out = bc.outlet_flow_func(100.0)

        if policy == "inlet":
            assert m_in == pytest.approx(m_ss - eps, rel=1e-9)
            assert m_out == pytest.approx(m_ss, rel=1e-9)
        elif policy == "outlet":
            assert m_in == pytest.approx(m_ss, rel=1e-9)
            assert m_out == pytest.approx(m_ss + eps, rel=1e-9)
        else:
            assert m_in == pytest.approx(m_ss - 0.5 * eps, rel=1e-9)
            assert m_out == pytest.approx(m_ss + 0.5 * eps, rel=1e-9)

        # All three policies produce net flow == -eps and deplete linepack by ~ eps * t_end
        assert (m_in - m_out) == pytest.approx(-eps, rel=1e-9)
        assert (res["line_pack"][-1] - res["line_pack"][0]) == pytest.approx(
            -eps * 400.0, rel=0.06
        )

    def test_min_pressure_trip_event_early_termination(self, shipped_pvt_funcs):
        rho_func, drho_dp_func, visc_func = shipped_pvt_funcs
        pipe_cfg, _, op_cfg, sim_cfg, data_cfg = self._base_configs(n_nodes=15, t_end=3600.0)
        pipe_cfg.dz_array = load_elevation_profile(data_cfg, pipe_cfg)
        fluid_cfg = FluidConfig(name="Multi-Component Mixture", viscosity_func=visc_func)
        friction_func = create_friction_factor_function(pipe_cfg, fluid_cfg, rho_func, verbose=False)
        p_steady = solve_steady_state(
            pipe_cfg, fluid_cfg, op_cfg, rho_func, friction_func, fixed_mass_flow=True
        )

        # Shut off inlet while maintaining heavy outlet draw so outlet pressure drops rapidly
        bc = BoundaryConditions(
            inlet_flow_func=lambda t: 0.0,
            outlet_flow_func=lambda t: 250.0,
            Tinlet_func=lambda t: KBA_T_INLET_K,
            Toutlet_func=lambda t: HRM_T_OUTLET_K,
        )
        cap_fn = create_capacitance_function(pipe_cfg, drho_dp_func)
        rhs_fn = create_rhs_function(
            pipe_cfg, fluid_cfg, bc, rho_func, friction_func, cap_fn
        )
        y0 = np.concatenate([p_steady, np.full(14, op_cfg.mass_flow)])

        # Set trip threshold slightly below initial outlet pressure so trip triggers quickly
        trip_pa = float(p_steady[-1] - 50_000.0)
        sim_cfg.min_pressure_Pa = trip_pa
        sim_cfg.n_nodes = 15
        sim_cfg.method = "BDF"

        out = run_transient_simulation(rhs_fn, y0, sim_cfg.t_end, sim_cfg)
        sol = out["solution"]

        assert sol.status == 1  # Terminated by terminal event
        assert 0.0 < sol.t[-1] < sim_cfg.t_end
        assert len(sol.t_events) == 1 and len(sol.t_events[0]) == 1
        min_final_p = float(np.min(sol.y[:15, -1]))
        assert min_final_p == pytest.approx(trip_pa, rel=1e-4)

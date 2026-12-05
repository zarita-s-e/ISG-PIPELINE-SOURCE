"""Unit and integration tests for PVT lookup generators, helpers, and k_c calibration.

Covers:
- engine/pvt_helpers.py
- engine/PVT_lookup.py
- engine/PVT_lookup_multicomponent.py
- engine/geo_kc_calibration.py
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.data_structures import DataFilesConfig, FluidConfig
from engine.properties import create_property_functions_from_npz, temperature_profile
from engine.pvt_helpers import compute_density, load_density_interpolator
from engine.PVT_lookup import (
    GasPropertyTableGenerator,
    LookupTableConfig as PureLookupTableConfig,
)
from engine.PVT_lookup_multicomponent import (
    LookupTableConfig as MixLookupTableConfig,
    MultiComponentGasPropertyTableGenerator,
    build_heos_mix_string,
    compute_props_heos,
)
from engine.geo_kc_calibration import fit_calibrated_model, run_geo_calibration

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_NPZ = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
SCADA_TRANSIENT_CSV = REPO_ROOT / "data" / "scada_transient_317h.csv"
ELEVATION_CSV = REPO_ROOT / "data" / "elevation_profile.csv"

NATURAL_GAS_COMPOSITION = {
    "Nitrogen": 0.021844,
    "CarbonDioxide": 0.000156,
    "Methane": 0.963636,
    "Ethane": 0.012160,
    "Propane": 0.001440,
    "IsoButane": 0.000175,
    "n-Butane": 0.000163,
    "Isopentane": 0.000066,
    "n-Pentane": 0.000020,
    "Neopentane": 0.0,
    "n-Hexane": 0.000035,
}


# ==============================================================================
# 1. pvt_helpers.py
# ==============================================================================


class TestPvtHelpers:
    def test_load_density_interpolator_and_compute_density(self):
        interp = load_density_interpolator(str(SHIPPED_NPZ))
        rho_fn, _, _ = create_property_functions_from_npz(
            DataFilesConfig(str(SHIPPED_NPZ), str(ELEVATION_CSV)),
            FluidConfig(name="Multi-Component Mixture"),
        )

        # Compare compute_density(P_bar, T_degC) in explicit bara and default barg modes vs SI rho_fn
        P_bar = np.array([60.0, 68.0, 74.0])
        T_degC = np.array([20.0, 32.0, 45.0])
        rho_helper_bara = compute_density(interp, P_bar, T_degC, unit="bara")
        rho_engine_bara = rho_fn(P_bar * 1e5, T_degC + 273.15)
        rho_helper_barg = compute_density(interp, P_bar, T_degC)
        rho_engine_barg = rho_fn((P_bar + 1.01325) * 1e5, T_degC + 273.15)

        assert rho_helper_bara.shape == (3,)
        np.testing.assert_allclose(rho_helper_bara, rho_engine_bara, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(rho_helper_barg, rho_engine_barg, rtol=1e-11, atol=1e-11)

        # Thermodynamic monotonicity: higher P -> higher rho; higher T -> lower rho
        rho_isotherm = compute_density(interp, np.array([55.0, 65.0, 75.0]), np.full(3, 30.0))
        assert np.all(np.diff(rho_isotherm) > 0.0)

        rho_isobar = compute_density(interp, np.full(3, 70.0), np.array([15.0, 30.0, 45.0]))
        assert np.all(np.diff(rho_isobar) < 0.0)


# ==============================================================================
# 2. PVT_lookup.py
# ==============================================================================


class TestPureFluidPVTLookup:
    def test_methane_3x3_table_generation_and_save(self, tmp_path):
        cfg = PureLookupTableConfig(
            fluid_name="Methane",
            p_min=50.0e5,
            p_max=70.0e5,
            T_min=280.0,
            T_max=320.0,
            nP=3,
            nT=3,
            output_dir=str(tmp_path),
        )
        gen = GasPropertyTableGenerator(cfg)
        gen.fill_property_grids()
        gen.handle_invalid_points()
        stats = gen.validate_table()
        saved_path = Path(gen.save_lookup_table())

        # Ensure only the .npz file was created in tmp_path (zero HTML files anywhere)
        created_files = list(tmp_path.iterdir())
        assert created_files == [saved_path]
        assert saved_path.suffix == ".npz"

        assert stats["failed_points"] == 0
        assert stats["success_rate"] == pytest.approx(100.0)
        assert 25.0 < stats["min_density"] < stats["max_density"] < 65.0
        assert 0.80 < stats["min_z_factor"] < stats["max_z_factor"] < 0.96

        # Inspect saved NPZ archive keys, shapes, and metadata
        with np.load(saved_path, allow_pickle=True) as data:
            expected_keys = {
                "P_grid",
                "T_grid",
                "rho_grid",
                "viscosity_grid",
                "drho_dp_grid",
                "z_factor_grid",
                "metadata",
            }
            assert expected_keys.issubset(set(data.files))
            assert data["P_grid"].shape == (3,)
            assert data["T_grid"].shape == (3,)
            for grid_key in ("rho_grid", "viscosity_grid", "drho_dp_grid", "z_factor_grid"):
                arr = data[grid_key]
                assert arr.shape == (3, 3)
                assert np.all(np.isfinite(arr))
                assert np.all(arr > 0.0)

            meta = json.loads(str(data["metadata"]))
            assert meta["fluid_name"] == "Methane"
            assert meta["nP"] == 3 and meta["nT"] == 3
            assert meta["total_points"] == 9

        # Verify create_interpolators() evaluates accurately at midpoint (60 bar, 300 K)
        interps = gen.create_interpolators()
        assert set(interps.keys()) == {"density", "viscosity", "drho_dp", "z_factor"}
        mid_rho = float(interps["density"](np.array([60.0e5, 300.0])).item())
        assert mid_rho == pytest.approx(gen.rho_grid[1, 1], rel=1e-12)


# ==============================================================================
# 3. PVT_lookup_multicomponent.py
# ==============================================================================


class TestMulticomponentPVTLookup:
    def test_build_heos_mix_string_and_validation(self):
        with pytest.raises(ValueError, match="Empty composition"):
            build_heos_mix_string({})

        # Unnormalized inputs with a zero component are normalized and stripped
        mix_str, fracs = build_heos_mix_string(
            {"Methane": 90.0, "Ethane": 10.0, "Neopentane": 0.0}
        )
        assert mix_str == "Methane&Ethane"
        assert len(fracs) == 2
        assert sum(fracs) == pytest.approx(1.0, rel=1e-12)
        assert fracs[0] == pytest.approx(0.9)
        assert fracs[1] == pytest.approx(0.1)

    def test_compute_props_heos_at_70bar_300k(self):
        props = compute_props_heos(NATURAL_GAS_COMPOSITION, T=300.0, P=70.0e5)

        assert props["mix_string"].startswith("HEOS::")
        assert sum(props["mole_fractions"]) == pytest.approx(1.0, rel=1e-12)
        assert props["T_K"] == pytest.approx(300.0)
        assert props["P_Pa"] == pytest.approx(70.0e5)
        assert 50.0 < props["density_kg_m3"] < 62.0
        assert 5e-6 < props["drhodP_kg_m3_per_Pa"] < 1.5e-5
        assert 1.1e-5 < props["viscosity_Pa_s"] < 1.6e-5
        assert 0.82 < props["z_factor"] < 0.92

        # Cross-check against shipped table at (70 bara, 300 K)
        interp = load_density_interpolator(str(SHIPPED_NPZ))
        rho_shipped = float(
            compute_density(interp, np.array([70.0]), np.array([300.0 - 273.15]), unit="bara")[0]
        )
        assert props["density_kg_m3"] == pytest.approx(rho_shipped, rel=5e-3)

    def test_handle_invalid_points_edt_imputation_and_sequential_save(self, tmp_path):
        cfg = MixLookupTableConfig(
            composition={"Methane": 0.95, "Nitrogen": 0.05},
            p_min=50.0e5,
            p_max=70.0e5,
            T_min=290.0,
            T_max=310.0,
            nP=4,
            nT=4,
            output_dir=str(tmp_path),
        )
        gen = MultiComponentGasPropertyTableGenerator(cfg)

        # Populate synthetic 4x4 grids with distinct known values: 100*i + j + 1
        ii, jj = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        base_grid = (100.0 * ii + jj + 1.0).astype(float)
        gen.rho_grid = base_grid.copy()
        gen.viscosity_grid = (base_grid * 1e-6).copy()
        gen.drho_dp_grid = (base_grid * 1e-7).copy()
        gen.z_factor_grid = np.full((4, 4), 0.9, dtype=float)

        # Inject NaNs at (0, 0) [unique nearest valid is (0, 1) if (1, 0) is also NaN!]
        # Specifically: make (0, 0) and (1, 0) NaN -> nearest valid to (0, 0) is (0, 1) [dist=1],
        # and nearest valid to (1, 0) is (1, 1) [dist=1, vs (2, 0) dist=1; make (2, 0) NaN too so (1, 1) is unique!]
        gen.rho_grid[0, 0] = np.nan
        gen.rho_grid[1, 0] = np.nan
        gen.rho_grid[2, 0] = np.nan
        gen.viscosity_grid[3, 3] = np.nan  # Make (3, 2) unique nearest by setting (2, 3) NaN? Let's set only (3,3) & (2,3) NaN -> (3,2) unique nearest to (3,3)!
        gen.viscosity_grid[2, 3] = np.nan
        gen.failed_points = 3

        gen.handle_invalid_points()

        assert not np.isnan(gen.rho_grid).any()
        assert not np.isnan(gen.viscosity_grid).any()
        # Unique Euclidean nearest valid cells:
        # For (0, 0): (0, 1) is at distance 1 -> value 2.0
        # For (1, 0): (1, 1) is at distance 1 -> value 102.0
        assert gen.rho_grid[0, 0] == pytest.approx(base_grid[0, 1])
        assert gen.rho_grid[1, 0] == pytest.approx(base_grid[1, 1])
        # For (3, 3): (3, 2) is at distance 1 -> value base_grid[3, 2] * 1e-6
        assert gen.viscosity_grid[3, 3] == pytest.approx(base_grid[3, 2] * 1e-6)

        # All-NaN grid raises RuntimeError
        gen_bad = MultiComponentGasPropertyTableGenerator(cfg)
        with pytest.raises(RuntimeError, match="No valid points"):
            gen_bad.handle_invalid_points()

        # Verify tiny 2x2 sequential HEOS fill + save in tmp_path (zero HTML files)
        cfg_small = MixLookupTableConfig(
            composition={"Methane": 0.96, "Ethane": 0.04},
            p_min=60.0e5,
            p_max=70.0e5,
            T_min=295.0,
            T_max=310.0,
            nP=2,
            nT=2,
            output_dir=str(tmp_path / "mix_out"),
        )
        gen_small = MultiComponentGasPropertyTableGenerator(cfg_small)
        gen_small.fill_property_grids(use_parallel=False)
        gen_small.handle_invalid_points()
        out_npz = Path(gen_small.save_lookup_table())
        assert out_npz.is_file()
        assert list((tmp_path / "mix_out").glob("*.html")) == []


# ==============================================================================
# 4. geo_kc_calibration.py
# ==============================================================================


class TestGeoKcCalibration:
    def test_fit_calibrated_model_exact_linear_recovery(self):
        time_hours = np.arange(0.0, 50.0, 1.0)
        # Non-collinear cumulative DCS trajectory
        delta_M_dcs = 2_000.0 * np.sin(time_hours / 6.0) + 150.0 * time_hours
        delta_M_dcs[0] = 0.0

        kc_true = 1.025
        b_true = -5400.0  # kg/h
        delta_M_th = kc_true * delta_M_dcs + b_true * time_hours
        delta_M_th[0] = 0.0

        model = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)

        assert model["kc_mean"] == pytest.approx(kc_true, rel=1e-12)
        assert model["drift_kg_per_h"] == pytest.approx(b_true, rel=1e-12)
        assert model["eps_inlet_kg_per_s"] == pytest.approx(-b_true / 3600.0, rel=1e-12)
        assert model["r2"] == pytest.approx(1.0, abs=1e-12)
        assert model["rmse"] == pytest.approx(0.0, abs=1e-8)
        assert model["prediction"][0] == 0.0

    def test_empirical_calibration_on_transient_csv_without_touching_repo(self, tmp_path):
        df = pd.read_csv(SCADA_TRANSIENT_CSV)
        df.columns = df.columns.str.strip()

        elev_df = pd.read_csv(ELEVATION_CSV)
        L_survey = float(elev_df["x"].max())  # 450,085.0 m
        diameter = 1.2192
        area = np.pi / 4.0 * diameter**2

        # 1) Direct fit_calibrated_model on scada_transient_317h.csv + elevation_profile.csv length + shipped NPZ
        n = len(df)
        q_net = df["INLET Q"].values - df["OUTLET Q"].values
        delta_M_dcs = np.zeros(n)
        for i in range(1, n):
            delta_M_dcs[i] = delta_M_dcs[i - 1] + 0.5 * (q_net[i - 1] + q_net[i]) * 3600.0

        n_seg = 50
        dx = L_survey / n_seg
        x_centers = np.linspace(dx / 2.0, L_survey - dx / 2.0, n_seg)
        s_centers = (x_centers / L_survey).reshape(1, -1)

        p_in = df["INLET P"].values.reshape(-1, 1)
        p_out = df["OUTLET P"].values.reshape(-1, 1)
        P_grid = np.sqrt(p_in**2 - s_centers * (p_in**2 - p_out**2))
        T_grid = temperature_profile(
            x_centers,
            0.0,
            L_survey,
            df["INLET T"].values.reshape(-1, 1),
            df["OUTLET T"].values.reshape(-1, 1),
        )

        rho_interp = load_density_interpolator(str(SHIPPED_NPZ))
        rho_grid = compute_density(rho_interp, P_grid.ravel(), T_grid.ravel()).reshape(n, n_seg)
        M_total = np.sum(rho_grid * (area * dx), axis=1)
        delta_M_th = M_total - M_total[0]
        time_hours = np.arange(n, dtype=float)

        fit = fit_calibrated_model(delta_M_dcs, delta_M_th, time_hours)
        assert fit["kc_mean"] == pytest.approx(1.024, abs=0.01)
        assert fit["r2"] > 0.98
        assert fit["eps_inlet_kg_per_s"] == pytest.approx(-fit["drift_kg_per_h"] / 3600.0, rel=1e-12)

        # 2) End-to-end run_geo_calibration writing HTML strictly into tmp_path
        tmp_npz = tmp_path / SHIPPED_NPZ.name
        shutil.copy2(SHIPPED_NPZ, tmp_npz)

        logs = []
        res = run_geo_calibration(
            df=df,
            pipeline_config={"length": 450_000.0, "diameter": diameter, "n_segments": 50},
            npz_path=str(tmp_npz),
            callback=logs.append,
        )
        cal = res["calibrated"]
        assert cal["kc_mean"] == pytest.approx(1.0238, abs=0.005)
        assert cal["r2"] > 0.98
        assert cal["eps_inlet_kg_per_s"] == pytest.approx(-cal["drift_kg_per_h"] / 3600.0, rel=1e-12)
        assert Path(res["html_path"]).parent == tmp_path
        assert Path(res["html_path"]).is_file()
        assert "Done." in logs

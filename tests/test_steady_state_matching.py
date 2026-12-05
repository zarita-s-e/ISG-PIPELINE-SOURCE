"""Pure-engine unit and integration tests for steady-state roughness matching."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from benchmarks.scada_accuracy import match_steady_state_roughness
from engine.data_structures import (
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
)
from engine.friction import create_friction_factor_function
from engine.properties import create_property_functions_from_npz, load_elevation_profile
from engine.steady_state import solve_steady_state


class TestSteadyStateMatching(unittest.TestCase):
    """Verify bounded scalar roughness inversion against the steady-state BVP solver."""

    def test_match_steady_state_roughness_recovers_nominal_config(self):
        result = match_steady_state_roughness(
            n_nodes=40,
            lower_bound_m=4.0e-5,
            upper_bound_m=1.2e-4,
            xatol=1.0e-6,
            maxiter=25,
        )
        self.assertGreaterEqual(result["n_ss_rows"], 1)
        self.assertAlmostEqual(result["optimal_roughness_m"], 7.47e-5, delta=2.0e-6)
        self.assertAlmostEqual(result["roughness_multiplier"], 1.0, delta=0.03)
        self.assertLess(result["mae_mf_kg_s"], 0.1)

    def test_synthetic_roughness_inversion_with_engine_bvp(self):
        """Recover a known synthetic pipe roughness using engine.solve_steady_state."""
        target_roughness_m = 6.2e-5
        pipe = PipelineConfig(
            length=450_085.0,
            diameter=1.2192,
            roughness=target_roughness_m,
            elevation_change=289.0,
            n_nodes=12,
        )
        fluid = FluidConfig(name="Multi-Component Mixture", viscosity=None)
        files = DataFilesConfig(
            pvt_lookup_file="lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz",
            elevation_file="data/elevation_profile.csv",
        )
        pipe.dz_array = load_elevation_profile(files, pipe)
        rho_fn, _, mu_fn = create_property_functions_from_npz(files, fluid)
        fluid.viscosity_func = mu_fn

        fric_true = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
        op_true = OperatingConditions(
            mass_flow=113.3,
            p_inlet=(70.05 + 1.01325) * 1e5,
            p_outlet=(64.77 + 1.01325) * 1e5,
            T_inlet=319.15,
            T_outlet=291.01,
        )
        p_prof = solve_steady_state(
            pipe, fluid, op_true, rho_fn, fric_true, fixed_mass_flow=False
        )
        self.assertTrue(np.all(np.isfinite(p_prof)))
        measured_flow = float(op_true.mass_flow)

        def objective(roughness_m: float) -> float:
            pipe.roughness = float(roughness_m)
            fric_fn = create_friction_factor_function(pipe, fluid, rho_fn, verbose=False)
            op = OperatingConditions(
                mass_flow=measured_flow,
                p_inlet=op_true.p_inlet,
                p_outlet=op_true.p_outlet,
                T_inlet=op_true.T_inlet,
                T_outlet=op_true.T_outlet,
            )
            solve_steady_state(pipe, fluid, op, rho_fn, fric_fn, fixed_mass_flow=False)
            return float((op.mass_flow - measured_flow) ** 2)

        opt = minimize_scalar(
            objective,
            bounds=(3.0e-5, 1.2e-4),
            method="bounded",
            options={"xatol": 1e-6, "maxiter": 25},
        )
        self.assertTrue(opt.success)
        self.assertAlmostEqual(float(opt.x), target_roughness_m, delta=2.0e-6)


if __name__ == "__main__":
    unittest.main()

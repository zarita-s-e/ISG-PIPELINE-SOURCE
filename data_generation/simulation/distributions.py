# ==============================================================================
# PROBABILITY DISTRIBUTIONS AND SAMPLING STRATEGIES
# ------------------------------------------------------------------------------
# This module provides statistical sampling methods (Uniform, Latin Hypercube,
# Grid Sweeps) to intelligently explore the highly-dimensional pipeline operating
# space. It ensures that steady-state initializations comprehensively cover the
# physical operating envelope without leaving massive gaps in the ML dataset.
# ==============================================================================

import numpy as np
from typing import Dict, List
from scipy.stats import qmc
from ..config import OperatingEnvelope, VariableBounds, ParameterSweepConfig


def sample_variable(rng: np.random.Generator, bounds: VariableBounds) -> float:
    """
    Sample a variable uniformly within its physical bounds.
    If the variable is static (min == max), return the nominal value.
    """
    if bounds.min == bounds.max:
        return bounds.nominal
    # Uniformly draw a random float within the range
    return float(rng.uniform(bounds.min, bounds.max))


def _get_steady_state_flow_bounds(envelope: OperatingEnvelope) -> VariableBounds:
    """
    Calculate the valid steady-state mass flow bounds.

    Context:
    In a true steady-state, the mass flow into the pipeline (INLET) must strictly equal
    the mass flow out of the pipeline (OUTLET). Therefore, the valid operating range
    is the mathematical intersection of the INLET flow bounds and the OUTLET flow bounds.
    """
    # The minimum valid flow is the highest of the two minimums
    min_flow = max(envelope.inlet_flow_kg_s.min, envelope.outlet_flow_kg_s.min)

    # The maximum valid flow is the lowest of the two maximums
    max_flow = min(envelope.inlet_flow_kg_s.max, envelope.outlet_flow_kg_s.max)

    # If the intersection is empty (min > max), steady-state is physically impossible
    if min_flow > max_flow:
        raise ValueError(
            f"INLET flow bounds [{envelope.inlet_flow_kg_s.min}, {envelope.inlet_flow_kg_s.max}] "
            f"and OUTLET flow bounds [{envelope.outlet_flow_kg_s.min}, {envelope.outlet_flow_kg_s.max}] "
            f"do not intersect. A valid steady-state initial flow cannot be sampled."
        )

    return VariableBounds(
        nominal=envelope.inlet_flow_kg_s.nominal, min=min_flow, max=max_flow
    )


def sample_operating_point(
    rng: np.random.Generator, envelope: OperatingEnvelope
) -> Dict[str, float]:
    """
    Sample a completely random initial steady-state operating point within the envelope.
    This creates a snapshot of the pipeline (Flow, P_in, P_out, T_in, T_out).
    """
    flow_bounds = _get_steady_state_flow_bounds(envelope)

    return {
        "mass_flow": sample_variable(rng, flow_bounds),
        "p_inlet": sample_variable(rng, envelope.inlet_pressure_Pa),
        "p_outlet": sample_variable(rng, envelope.outlet_pressure_Pa),
        "T_inlet": sample_variable(rng, envelope.inlet_temperature_K),
        "T_outlet": sample_variable(rng, envelope.outlet_temperature_K),
    }


def sample_near_boundary(
    rng: np.random.Generator,
    bounds: VariableBounds,
    boundary: str = "min",
    density_factor: float = 0.2,
) -> float:
    """
    Sample a variable with a strong bias towards one of its extremes (min or max).

    Context:
    ML models often struggle with edge cases. This function allows us to deliberately
    generate scenarios where the pipeline operates precariously close to its limits,
    enriching the dataset with critical boundary-case behavior.
    """
    if bounds.min == bounds.max:
        return bounds.nominal

    # Calculate the width of the targeting zone based on the density_factor
    range_width = bounds.max - bounds.min
    target_width = range_width * density_factor

    if boundary == "min":
        # Uniformly sample within the bottom X% of the range
        return float(rng.uniform(bounds.min, bounds.min + target_width))
    elif boundary == "max":
        # Uniformly sample within the top X% of the range
        return float(rng.uniform(bounds.max - target_width, bounds.max))
    else:
        raise ValueError(f"Unknown boundary type: {boundary}")


def generate_lhs_operating_points(
    n_samples: int, envelope: OperatingEnvelope, sweep_config: ParameterSweepConfig, seed: int = 42
) -> List[Dict[str, float]]:
    """
    Generate n_samples using Latin Hypercube Sampling (LHS).

    Context:
    Pure random sampling can leave clusters and gaps. LHS divides each dimension
    into equally probable intervals, guaranteeing a highly stratified and comprehensive
    coverage of the 8-dimensional operating space (m, Pin, Pout, Tin, Tout, and 3 sweep config params).
    """
    # Initialize Quasi-Monte Carlo LHS sampler for 7 dimensions
    sampler = qmc.LatinHypercube(d=7, seed=seed)

    # Generate points in [0, 1] unit hypercube
    sample_grid = sampler.random(n=n_samples)

    # Map the 7 dimensions to their respective physical bounds
    variables = [
        ("p_inlet", envelope.inlet_pressure_Pa),
        ("p_outlet", envelope.outlet_pressure_Pa),
        ("T_inlet", envelope.inlet_temperature_K),
        ("T_outlet", envelope.outlet_temperature_K),
        ("roughness_multiplier", sweep_config.roughness_multiplier),
        ("kc_multiplier", sweep_config.kc_multiplier),
        ("inlet_drift_kg_s", sweep_config.inlet_drift_kg_s),
    ]

    l_bounds = [v[1].min for v in variables]
    u_bounds = [v[1].max for v in variables]

    # Scale the [0, 1] unit coordinates to physical engineering units
    scaled_samples = qmc.scale(sample_grid, l_bounds, u_bounds)

    # Package into a list of dictionaries for easier consumption
    points = []
    for i in range(n_samples):
        point = {var[0]: float(scaled_samples[i, j]) for j, var in enumerate(variables)}
        points.append(point)

    return points


def generate_grid_sweep_operating_points(
    envelope: OperatingEnvelope, points_per_dim: int = 3
) -> List[Dict[str, float]]:
    """
    Generate a structured, deterministic grid sweep of the operating space.

    Context:
    Useful for strict verification and testing rather than ML training.
    It creates a dense combinatorial mesh (e.g., 3x3x3x3x3 = 243 simulations).
    """
    flow_bounds = _get_steady_state_flow_bounds(envelope)

    variables = [
        ("mass_flow", flow_bounds),
        ("p_inlet", envelope.inlet_pressure_Pa),
        ("p_outlet", envelope.outlet_pressure_Pa),
        ("T_inlet", envelope.inlet_temperature_K),
        ("T_outlet", envelope.outlet_temperature_K),
    ]

    grids = []
    for _, bounds in variables:
        if bounds.min == bounds.max:
            grids.append([bounds.nominal])
        else:
            # Create linearly spaced nodes across the dimension
            grids.append(np.linspace(bounds.min, bounds.max, points_per_dim).tolist())

    # Compute the N-dimensional cartesian product (mesh)
    mesh = np.meshgrid(*grids, indexing="ij")
    flat_mesh = [m.flatten() for m in mesh]

    # Reconstruct into dictionaries
    points = []
    for i in range(len(flat_mesh[0])):
        point = {var[0]: float(flat_mesh[j][i]) for j, var in enumerate(variables)}
        points.append(point)

    return points

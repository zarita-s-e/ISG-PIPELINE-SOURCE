import numpy as np
from typing import Dict, List
from scipy.stats import qmc
from .config import OperatingEnvelope, VariableBounds

def sample_variable(rng: np.random.Generator, bounds: VariableBounds) -> float:
    """Sample a variable uniformly within its bounds."""
    if bounds.min == bounds.max:
        return bounds.nominal
    return float(rng.uniform(bounds.min, bounds.max))

def _get_steady_state_flow_bounds(envelope: OperatingEnvelope) -> VariableBounds:
    """Get the valid intersection of KBA and HRM flow bounds for steady-state."""
    min_flow = max(envelope.kba_flow_kg_s.min, envelope.hrm_flow_kg_s.min)
    max_flow = min(envelope.kba_flow_kg_s.max, envelope.hrm_flow_kg_s.max)
    
    if min_flow > max_flow:
        raise ValueError(f"KBA flow bounds [{envelope.kba_flow_kg_s.min}, {envelope.kba_flow_kg_s.max}] "
                         f"and HRM flow bounds [{envelope.hrm_flow_kg_s.min}, {envelope.hrm_flow_kg_s.max}] "
                         f"do not intersect. A valid steady-state initial flow cannot be sampled.")
                         
    return VariableBounds(
        nominal=envelope.kba_flow_kg_s.nominal,
        min=min_flow,
        max=max_flow
    )

def sample_operating_point(rng: np.random.Generator, envelope: OperatingEnvelope) -> Dict[str, float]:
    """Sample initial steady-state operating point within the envelope."""
    flow_bounds = _get_steady_state_flow_bounds(envelope)
    
    return {
        "mass_flow": sample_variable(rng, flow_bounds),
        "p_inlet": sample_variable(rng, envelope.kba_pressure_Pa),
        "p_outlet": sample_variable(rng, envelope.hrm_pressure_Pa),
        "T_inlet": sample_variable(rng, envelope.kba_temperature_K),
        "T_outlet": sample_variable(rng, envelope.hrm_temperature_K),
    }

def sample_near_boundary(rng: np.random.Generator, bounds: VariableBounds, boundary: str = "min", density_factor: float = 0.2) -> float:
    """
    Sample a variable biased towards one of its bounds.
    density_factor controls how close to the boundary it should be (0.0 to 1.0).
    """
    if bounds.min == bounds.max:
        return bounds.nominal
        
    range_width = bounds.max - bounds.min
    target_width = range_width * density_factor
    
    if boundary == "min":
        return float(rng.uniform(bounds.min, bounds.min + target_width))
    elif boundary == "max":
        return float(rng.uniform(bounds.max - target_width, bounds.max))
    else:
        raise ValueError(f"Unknown boundary type: {boundary}")

def generate_lhs_operating_points(n_samples: int, envelope: OperatingEnvelope, seed: int = 42) -> List[Dict[str, float]]:
    """Generate n_samples using Latin Hypercube Sampling for continuous operating envelope variables."""
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    sample_grid = sampler.random(n=n_samples)
    
    flow_bounds = _get_steady_state_flow_bounds(envelope)
    
    variables = [
        ("mass_flow", flow_bounds),
        ("p_inlet", envelope.kba_pressure_Pa),
        ("p_outlet", envelope.hrm_pressure_Pa),
        ("T_inlet", envelope.kba_temperature_K),
        ("T_outlet", envelope.hrm_temperature_K)
    ]
    
    l_bounds = [v[1].min for v in variables]
    u_bounds = [v[1].max for v in variables]
    
    # Scale from [0, 1] to bounds
    scaled_samples = qmc.scale(sample_grid, l_bounds, u_bounds)
    
    points = []
    for i in range(n_samples):
        point = {var[0]: float(scaled_samples[i, j]) for j, var in enumerate(variables)}
        points.append(point)
        
    return points

def generate_grid_sweep_operating_points(envelope: OperatingEnvelope, points_per_dim: int = 3) -> List[Dict[str, float]]:
    """Generate a structured grid sweep of operating points."""
    flow_bounds = _get_steady_state_flow_bounds(envelope)
    
    variables = [
        ("mass_flow", flow_bounds),
        ("p_inlet", envelope.kba_pressure_Pa),
        ("p_outlet", envelope.hrm_pressure_Pa),
        ("T_inlet", envelope.kba_temperature_K),
        ("T_outlet", envelope.hrm_temperature_K)
    ]
    
    grids = []
    for _, bounds in variables:
        if bounds.min == bounds.max:
            grids.append([bounds.nominal])
        else:
            grids.append(np.linspace(bounds.min, bounds.max, points_per_dim).tolist())
            
    mesh = np.meshgrid(*grids, indexing='ij')
    flat_mesh = [m.flatten() for m in mesh]
    
    points = []
    for i in range(len(flat_mesh[0])):
        point = {var[0]: float(flat_mesh[j][i]) for j, var in enumerate(variables)}
        points.append(point)
        
    return points

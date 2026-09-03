from typing import Tuple, Callable, Dict, Any, List, Optional
from pathlib import Path

from engine.data_structures import *
from engine.boundary_conditions import *

import json
import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, interp1d

_pchip_model = joblib.load("data/temperature_shape_model.pkl")

def temperature_profile(x, x_min, x_max, T_start, T_end):
    """
    Generate temperature profile between x_min and x_max using learned shape.
    
    This function uses a data-driven PCHIP (Piecewise Cubic Hermite Interpolating
    Polynomial) interpolator that was trained on actual temperature profile data.
    Unlike a linear model, this captures the real non-linear temperature distribution
    that occurs in pipelines due to heat transfer effects.
    
    Args:
        x: Position(s) along pipeline [m] - can be scalar or array
        x_min: Start position (inlet) [m]
        x_max: End position (outlet) [m]
        T_start: Temperature at inlet [K]
        T_end: Temperature at outlet [K]
    
    Returns:
        Temperature at position(s) x [K] - scalar or array matching input x
    
    Physical Meaning:
        The learned shape captures real physics like:
        - Non-uniform heat transfer along the pipe
        - Boundary layer effects near inlet/outlet
        - Soil thermal properties variations
    """
    # Normalize position to [0, 1]
    s = (x - x_min) / (x_max - x_min)
    
    # Get normalized shape from learned model
    f = _pchip_model(s)
    
    # Scale to actual temperature range
    return T_start + f * (T_end - T_start)

def load_elevation_profile(
    data_files_config: DataFilesConfig,
    pipeline_config: PipelineConfig
) -> np.ndarray:
    """
    Load pipeline elevation profile from CSV and interpolate to pipeline nodes.
    
    Args:
        data_files_config: Configuration with file paths
        pipeline_config: Pipeline configuration (for n_nodes, length)
    
    Returns:
        dz_array: Array of elevation changes between nodes [m] (length n_nodes-1)
    """
    
    print("")
    print(f" ELEVATION PROFILE ".center(80, '━'))
    
    # Load CSV file
    csv_path = Path(data_files_config.elevation_file)
    if not csv_path.exists():
        raise FileNotFoundError(f"Elevation file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"  Loading: {csv_path.name}")
    
    # Validate columns
    if 'x' not in df.columns or 'z' not in df.columns:
        raise ValueError("CSV must contain 'x' and 'z' columns")
    
    # Extract data
    x_data = df['x'].values  # Distance along pipeline [m]
    z_data = df['z'].values  # Elevation [m]
    
    print(f"  Points: {len(x_data)} | Distance: {x_data.min():.0f}-{x_data.max():.0f} m | Elevation: {z_data.min():.0f}-{z_data.max():.0f} m")
    
    # Check if data covers pipeline length
    if x_data.max() < pipeline_config.length:
        raise ValueError(
            f"Elevation data only covers {x_data.max():.1f} m, "
            f"but pipeline length is {pipeline_config.length:.1f} m"
        )
    
    # Interpolate to pipeline nodes
    x_nodes = np.linspace(0, pipeline_config.length, pipeline_config.n_nodes)
    z_nodes = np.interp(x_nodes, x_data, z_data)
    
    # Calculate dz between nodes (n_nodes - 1 segments)
    dz_array = np.diff(z_nodes)
    
    total_dz = z_nodes[-1] - z_nodes[0]
    print(f"  Interpolated: {pipeline_config.n_nodes} nodes | Total Δz: {total_dz:+.1f} m | Max segment: {np.max(np.abs(dz_array)):.1f} m")
    
    return dz_array

def create_property_functions_from_npz(
    data_files_config: DataFilesConfig,
    fluid_config: FluidConfig
) -> Tuple[Callable, Callable, Callable]:
    """
    Load pre-computed gas property functions from NPZ lookup table.
    
    Args:
        data_files_config: Configuration with file paths
        fluid_config: Fluid properties (used for validation)
    
    Returns:
        (rho_func, drho_dp_func, viscosity_func): Functions taking (P, T)
    """
    
    print("")
    print(f" GAS PROPERTIES (PVT LOOKUP) ".center(80, '━'))
    
    # Load NPZ file
    npz_path = Path(data_files_config.pvt_lookup_file)
    if not npz_path.exists():
        raise FileNotFoundError(f"PVT lookup file not found: {npz_path}")
    
    print(f"  Loading: {npz_path.name}")
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract grids
    P_grid = data['P_grid']
    T_grid = data['T_grid']
    rho_grid = data['rho_grid']
    drho_dp_grid = data['drho_dp_grid']
    viscosity_grid = data['viscosity_grid']
    
    # Load and display metadata
    metadata = json.loads(str(data['metadata']))
    print(f"  Fluid: {metadata['fluid_name']}")
    print(f"  P: {metadata['p_min']/1e5:.1f}-{metadata['p_max']/1e5:.1f} bar | T: {metadata['T_min']:.0f}-{metadata['T_max']:.0f} K | Grid: {metadata['nP']}×{metadata['nT']}")
    
    # Validate fluid name matches
    if metadata['fluid_name'].lower() != fluid_config.name.lower():
        print(f"  ⚠️  WARNING: Fluid mismatch! NPZ={metadata['fluid_name']}, Config={fluid_config.name}")
    
    rho_interpolator = RegularGridInterpolator(
        (P_grid, T_grid),
        rho_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )
    
    drhodp_interpolator = RegularGridInterpolator(
        (P_grid, T_grid),
        drho_dp_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )
    
    viscosity_interpolator = RegularGridInterpolator(
        (P_grid, T_grid),
        viscosity_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )
    
    def rho_func(P, T):
        """
        Density function supporting both scalar and vectorized calls.
        """
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = rho_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    def drho_dp_func(P, T):
        """
        Density derivative function supporting both scalar and vectorized calls.
        """
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = drhodp_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    def viscosity_func(P, T):
        """
        Viscosity function supporting both scalar and vectorized calls.
        """
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = viscosity_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    print("  ✓ Properties loaded (vectorized interpolation enabled)")
    
    return rho_func, drho_dp_func, viscosity_func

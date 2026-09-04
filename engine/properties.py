"""
===============================================================================
      ____  ____   ___  ____  _____  ____  _____  ___  _____  ____  
     |  _ \|  _ \ / _ \|  _ \| ____||  _ \|_   _||_ _|| ____|/ ___| 
     | |_) | |_) | | | | |_) |  _|  | |_) | | |   | | |  _|  \___ \ 
     |  __/|  _ <| |_| |  __/| |___ |  _ <  | |   | | | |___  ___) |
     |_|   |_| \_\\___/|_|   |_____||_| \_\ |_|  |___||_____||____/ 
                                                                    
              PIPELINE THERMOPHYSICAL & SPATIAL PROPERTIES          
===============================================================================

This module handles the physical landscape over which the transient 
simulation operates. It provides functions to map the elevation survey 
onto the discretized nodes, apply the non-isothermal temperature model, 
and load the gas equation-of-state (PVT) lookups.

Context:
1. Temperature Model: Real pipelines are not isothermal. Joule-Thomson 
   effects and soil heat transfer create complex thermal boundary layers.
   We use a data-driven PCHIP interpolator trained on field data.
2. Elevation: Gravity imposes a hydrostatic head against flow:
   ΔP_gravity = -ρ * g * Δz.
   We load survey data and interpolate it onto the computational mesh.
===============================================================================
"""
from typing import Tuple, Callable, Dict, Any, List, Optional
from pathlib import Path

from engine.data_structures import *
from engine.boundary_conditions import *

import json
import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, interp1d

# Load the pre-trained non-isothermal temperature shape model
_pchip_model = joblib.load("data/temperature_shape_model.pkl")

def temperature_profile(x, x_min, x_max, T_start, T_end):
    """
    Generates a non-linear temperature profile along the pipeline using a 
    learned PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) shape.
    
    Context:
    Standard simulations often assume an isothermal profile or a simplistic 
    linear gradient. However, real-world field data indicates thermal boundary 
    layers near compressor stations (due to discharge heating) and distinct 
    Joule-Thomson cooling effects over long distances. This function applies 
    a normalized shape learned from actual DCS temperature profiles to 
    accurately capture these non-linearities without the computational overhead 
    of solving the full energy conservation equation.
    
    Parameters
    ----------
    x : float or np.ndarray
        The spatial position(s) along the pipeline [m].
    x_min : float
        The start position of the pipeline (typically 0.0) [m].
    x_max : float
        The end position of the pipeline (total length L) [m].
    T_start : float
        The boundary temperature at the inlet [K].
    T_end : float
        The boundary temperature at the outlet [K].
        
    Returns
    -------
    float or np.ndarray
        The computed temperature(s) at the requested spatial position(s) [K].
    """
    # Normalize the spatial coordinate to a dimensionless domain [0, 1]
    s = (x - x_min) / (x_max - x_min)
    
    # Retrieve the normalized shape function value from the trained model
    f = _pchip_model(s)
    
    # Scale the normalized shape to match the physical boundary conditions
    return T_start + f * (T_end - T_start)

def load_elevation_profile(
    data_files_config: DataFilesConfig,
    pipeline_config: PipelineConfig
) -> np.ndarray:
    """
    Loads pipeline elevation data from a survey CSV and maps it onto the 
    staggered computational mesh.
    
    Context:
    The momentum conservation equation includes a source term for gravitational 
    forces: F_g = -ρ * g * sin(θ). For discrete segments, this manifests as 
    hydrostatic pressure changes: ΔP = ρ * g * Δz. 
    Uphill sections (Δz > 0) impede flow and drop pressure; downhill sections 
    (Δz < 0) assist flow. This function discretizes the high-resolution survey 
    onto the (n_nodes - 1) momentum control volumes.

    Parameters
    ----------
    data_files_config : DataFilesConfig
        Configuration object containing the path to the elevation CSV.
    pipeline_config : PipelineConfig
        Pipeline configuration detailing total length and number of nodes.

    Returns
    -------
    np.ndarray
        An array of length (n_nodes - 1) containing the elevation change (Δz) 
        across each spatial segment [m].
    """
    
    print("")
    print(f" ELEVATION PROFILE ".center(80, '━'))
    
    csv_path = Path(data_files_config.elevation_file)
    if not csv_path.exists():
        raise FileNotFoundError(f"Elevation file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"  Loading: {csv_path.name}")
    
    if 'x' not in df.columns or 'z' not in df.columns:
        raise ValueError("CSV must contain 'x' and 'z' columns representing distance and elevation.")
    
    x_data = df['x'].values  # Distance along pipeline [m]
    z_data = df['z'].values  # Absolute elevation [m]
    
    print(f"  Points: {len(x_data)} | Distance: {x_data.min():.0f}-{x_data.max():.0f} m | Elevation: {z_data.min():.0f}-{z_data.max():.0f} m")
    
    if x_data.max() < pipeline_config.length:
        raise ValueError(
            f"Elevation data only covers {x_data.max():.1f} m, "
            f"but the configured pipeline length is {pipeline_config.length:.1f} m."
        )
    
    # Create the computational mesh nodes
    x_nodes = np.linspace(0, pipeline_config.length, pipeline_config.n_nodes)
    
    # Interpolate survey elevations onto the computational nodes
    z_nodes = np.interp(x_nodes, x_data, z_data)
    
    # Compute the elevation difference (Δz) for each of the (n_nodes - 1) segments
    dz_array = np.diff(z_nodes)
    
    total_dz = z_nodes[-1] - z_nodes[0]
    print(f"  Interpolated: {pipeline_config.n_nodes} nodes | Total Δz: {total_dz:+.1f} m | Max segment Δz: {np.max(np.abs(dz_array)):.1f} m")
    
    return dz_array

def create_property_functions_from_npz(
    data_files_config: DataFilesConfig,
    fluid_config: FluidConfig
) -> Tuple[Callable, Callable, Callable]:
    """
    Instantiates fast, vectorized property lookup functions from a pre-computed NPZ table.
    
    Context:
    The core differential equations require gas density (ρ), dynamic viscosity (μ), 
    and the isothermal compressibility derivative (∂ρ/∂P)_T. Evaluating the 
    Helmholtz Energy Equation of State (HEOS) at every node for thousands of time 
    steps is computationally prohibitive. Instead, we use `RegularGridInterpolator` 
    over a high-resolution (P, T) grid.

    Parameters
    ----------
    data_files_config : DataFilesConfig
        Configuration object containing the path to the PVT lookup NPZ file.
    fluid_config : FluidConfig
        Configuration object describing the fluid (used here for safety validation).

    Returns
    -------
    Tuple[Callable, Callable, Callable]
        Three functions (rho_func, drho_dp_func, viscosity_func) that accept 
        pressure (P) in Pascals and temperature (T) in Kelvin, and return 
        density [kg/m³], the density derivative w.r.t pressure [kg/m³/Pa], 
        and viscosity [Pa·s] respectively. They handle both scalar and vectorized queries.
    """
    
    print("")
    print(f" GAS PROPERTIES (PVT LOOKUP) ".center(80, '━'))
    
    npz_path = Path(data_files_config.pvt_lookup_file)
    if not npz_path.exists():
        raise FileNotFoundError(f"PVT lookup file not found: {npz_path}")
    
    print(f"  Loading: {npz_path.name}")
    data = np.load(npz_path, allow_pickle=True)
    
    P_grid = data['P_grid']
    T_grid = data['T_grid']
    rho_grid = data['rho_grid']
    drho_dp_grid = data['drho_dp_grid']
    viscosity_grid = data['viscosity_grid']
    
    metadata = json.loads(str(data['metadata']))
    print(f"  Fluid: {metadata['fluid_name']}")
    print(f"  P range: {metadata['p_min']/1e5:.1f}-{metadata['p_max']/1e5:.1f} bar | T range: {metadata['T_min']:.0f}-{metadata['T_max']:.0f} K | Grid: {metadata['nP']}×{metadata['nT']}")
    
    if metadata['fluid_name'].lower() != fluid_config.name.lower():
        print(f"  ⚠️  WARNING: Fluid mismatch! NPZ={metadata['fluid_name']}, Config={fluid_config.name}")
    
    # We suppress bounds errors to prevent hard crashes if a transient spike 
    # briefly pushes a node marginally outside the grid domain.
    rho_interpolator = RegularGridInterpolator((P_grid, T_grid), rho_grid, method='linear', bounds_error=False, fill_value=None)
    drhodp_interpolator = RegularGridInterpolator((P_grid, T_grid), drho_dp_grid, method='linear', bounds_error=False, fill_value=None)
    viscosity_interpolator = RegularGridInterpolator((P_grid, T_grid), viscosity_grid, method='linear', bounds_error=False, fill_value=None)
    
    def rho_func(P, T):
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = rho_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    def drho_dp_func(P, T):
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = drhodp_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    def viscosity_func(P, T):
        P = np.atleast_1d(P)
        T = np.atleast_1d(T)
        pts = np.column_stack([P, T])
        vals = viscosity_interpolator(pts)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals
    
    print("  ✓ Properties loaded (vectorized interpolation enabled)")
    
    return rho_func, drho_dp_func, viscosity_func

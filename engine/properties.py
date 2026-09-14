r"""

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

from numba import njit

# Load the pre-trained non-isothermal temperature shape model
_project_root = Path(__file__).resolve().parent.parent
_pchip_model = joblib.load(str(_project_root / "data" / "temperature_shape_model.pkl"))

@njit(cache=True)
def bilinear_interp_2d_uniform(
    P: np.ndarray,
    T: np.ndarray,
    grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
) -> np.ndarray:
    """
    High-performance 2D bilinear interpolation kernel for uniform rectangular grids.
    Executes in compiled C machine code via Numba, avoiding Python memory allocations.
    """
    n = len(P)
    out = np.empty(n, dtype=np.float64)
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT

    for i in range(n):
        p_val = P[i]
        t_val = T[i]

        # Clamp P to domain boundaries
        if p_val <= P_min:
            p_idx = 0
            u = 0.0
        elif p_val >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_val - P_min) / dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        # Clamp T to domain boundaries
        if t_val <= T_min:
            t_idx = 0
            v = 0.0
        elif t_val >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_val - T_min) / dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        # Bilinear interpolation weights over 4 cell corners
        v00 = grid[p_idx, t_idx]
        v10 = grid[p_idx + 1, t_idx]
        v01 = grid[p_idx, t_idx + 1]
        v11 = grid[p_idx + 1, t_idx + 1]

        out[i] = (
            (1.0 - u) * (1.0 - v) * v00
            + u * (1.0 - v) * v10
            + (1.0 - u) * v * v01
            + u * v * v11
        )
    return out

def temperature_profile(x, x_min, x_max, T_start, T_end):
    """
    Generates a non-linear temperature profile along the pipeline using a 
    learned PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) shape.
    """
    s = (x - x_min) / (x_max - x_min)
    f = _pchip_model(s)
    return T_start + f * (T_end - T_start)

def load_elevation_profile(
    data_files_config: DataFilesConfig,
    pipeline_config: PipelineConfig
) -> np.ndarray:
    """
    Loads pipeline elevation data from a survey CSV and maps it onto the 
    staggered computational mesh.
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
    rho_grid = np.ascontiguousarray(data['rho_grid'], dtype=np.float64)
    drho_dp_grid = np.ascontiguousarray(data['drho_dp_grid'], dtype=np.float64)
    viscosity_grid = np.ascontiguousarray(data['viscosity_grid'], dtype=np.float64)
    
    metadata = json.loads(str(data['metadata']))
    print(f"  Fluid: {metadata['fluid_name']}")
    print(f"  P range: {metadata['p_min']/1e5:.1f}-{metadata['p_max']/1e5:.1f} bar | T range: {metadata['T_min']:.0f}-{metadata['T_max']:.0f} K | Grid: {metadata['nP']}×{metadata['nT']}")
    
    if metadata['fluid_name'].lower() != fluid_config.name.lower():
        print(f"  ⚠️  WARNING: Fluid mismatch! NPZ={metadata['fluid_name']}, Config={fluid_config.name}")

    P_min = float(P_grid[0])
    dP = float(P_grid[1] - P_grid[0])
    nP = int(len(P_grid))

    T_min = float(T_grid[0])
    dT = float(T_grid[1] - T_grid[0])
    nT = int(len(T_grid))

    def rho_func(P, T):
        P_arr = np.atleast_1d(P)
        T_arr = np.atleast_1d(T)
        vals = bilinear_interp_2d_uniform(P_arr, T_arr, rho_grid, P_min, dP, nP, T_min, dT, nT)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals

    def drho_dp_func(P, T):
        P_arr = np.atleast_1d(P)
        T_arr = np.atleast_1d(T)
        vals = bilinear_interp_2d_uniform(P_arr, T_arr, drho_dp_grid, P_min, dP, nP, T_min, dT, nT)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals

    def viscosity_func(P, T):
        P_arr = np.atleast_1d(P)
        T_arr = np.atleast_1d(T)
        vals = bilinear_interp_2d_uniform(P_arr, T_arr, viscosity_grid, P_min, dP, nP, T_min, dT, nT)
        if np.isscalar(P) or P.shape == ():
            return float(vals[0])
        return vals

    print("  ✓ Properties loaded (Numba JIT uniform grid interpolation enabled)")
    
    return rho_func, drho_dp_func, viscosity_func

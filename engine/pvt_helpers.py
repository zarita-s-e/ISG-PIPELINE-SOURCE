"""
===============================================================================
      ____ __     __ _____   _   _  _____  _      ____  _____  ____   ____  
     |  _ \\ \   / /|_   _| | | | || ____|| |    |  _ \| ____||  _ \ / ___| 
     | |_) |\ \ / /   | |   | |_| ||  _|  | |    | |_) |  _|  | |_) |\___ \ 
     |  __/  \ V /    | |   |  _  || |___ | |___ |  __/| |___ |  _ <  ___) |
     |_|      \_/     |_|   |_| |_||_____||_____||_|   |_____||_| \_\|____/ 
                                                                            
                      PVT LOOKUP TABLE HELPERS                              
===============================================================================

This module provides utility functions for loading and querying the 
pre-computed pressure-volume-temperature (PVT) lookup tables. 

Context:
Rather than evaluating the complex multi-parameter Helmholtz Energy Equation 
of State (HEOS) at every time step and every spatial node (which is computationally 
prohibitive for transient simulations), the engine queries a regular grid interpolator.
This approach reduces property evaluation time by 2-3 orders of magnitude while 
preserving high accuracy over the operational domain.
===============================================================================
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def load_density_interpolator(npz_path):
    """
    Loads a pre-computed PVT lookup table from an NPZ file and constructs 
    a fast 2D linear interpolator for gas density.
    
    The pre-computed table is expected to contain a uniform mesh grid of 
    Pressure (P_grid) and Temperature (T_grid), alongside the corresponding 
    density evaluations (rho_grid).

    Parameters
    ----------
    npz_path : str
        The file path to the saved numpy zip archive containing the PVT grids.

    Returns
    -------
    RegularGridInterpolator
        A scipy interpolator object optimized for rapid vectorized lookups. 
        It expects queries in the form (Pressure [Pa], Temperature [K]) and 
        returns Density [kg/m^3]. Bounds errors are suppressed to prevent 
        simulation crashes during extreme numerical excursions.
    """
    data = np.load(npz_path, allow_pickle=True)
    P_grid = data['P_grid']
    T_grid = data['T_grid']
    rho_grid = data['rho_grid']

    interpolator = RegularGridInterpolator(
        (P_grid, T_grid),
        rho_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )
    return interpolator

def compute_density(interpolator, P_bar, T_degC):
    """
    Computes the gas density at given conditions by querying the PVT interpolator.
    
    This function handles the necessary unit conversions from the standard 
    engineering units (barg/bar and Celsius) used throughout the UI to the 
    absolute SI units (Pascals and Kelvin) required by the underlying 
    thermodynamic grid.

    Parameters
    ----------
    interpolator : RegularGridInterpolator
        The pre-loaded PVT grid interpolator.
    P_bar : float or np.ndarray
        The gas pressure in absolute bar (or barg, depending on the UI context 
        convention, though typically absolute bar is passed here).
    T_degC : float or np.ndarray
        The gas temperature in degrees Celsius.

    Returns
    -------
    float or np.ndarray
        The interpolated gas density in kg/m^3.
    """
    # Convert pressure to Pascals (SI)
    P_pa = P_bar * 1e5
    
    # Convert temperature to Kelvin (SI)
    T_K = T_degC + 273.15
    
    # Column stack forms the (N, 2) array required by RegularGridInterpolator
    pts = np.column_stack([P_pa, T_K])
    return interpolator(pts)

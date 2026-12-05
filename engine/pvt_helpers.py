"""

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

ATMOSPHERIC_PRESSURE_BAR = 1.01325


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


def compute_density(interpolator, P_bar, T_degC, unit: str = "barg"):
    """
    Computes the gas density at given conditions by querying the PVT interpolator.
    
    This function handles the necessary unit conversions from plant/engineering
    units (gauge bar ``"barg"`` or absolute bar ``"bara"``, and degrees Celsius)
    to the absolute SI units (Pascals and Kelvin) required by the underlying
    thermodynamic grid.

    Parameters
    ----------
    interpolator : RegularGridInterpolator
        The pre-loaded PVT grid interpolator expecting ``(P_Pa, T_K)``.
    P_bar : float or np.ndarray
        Gas pressure in ``barg`` (gauge bar, default) or ``bara`` (absolute bar),
        controlled by ``unit``.
    T_degC : float or np.ndarray
        Gas temperature in degrees Celsius.
    unit : {"barg", "bara"}, optional
        Pressure unit convention for ``P_bar``. Defaults to ``"barg"``, converting
        via ``P_Pa = (P_bar + 1.01325) * 1e5``. Pass ``unit="bara"`` for absolute
        bar (``P_Pa = P_bar * 1e5``).

    Returns
    -------
    np.ndarray
        The interpolated gas density in kg/m^3.
    """
    unit_norm = str(unit).strip().lower()
    P_arr = np.asarray(P_bar, dtype=np.float64)
    T_arr = np.asarray(T_degC, dtype=np.float64)

    if unit_norm == "barg":
        P_pa = (P_arr + ATMOSPHERIC_PRESSURE_BAR) * 1e5
    elif unit_norm == "bara":
        P_pa = P_arr * 1e5
    else:
        raise ValueError(
            f"Unsupported pressure unit '{unit}'. Expected 'barg' or 'bara'."
        )

    # Convert temperature to Kelvin (SI)
    T_K = T_arr + 273.15

    # Column stack forms the (N, 2) array required by RegularGridInterpolator
    pts = np.column_stack([P_pa, T_K])
    return interpolator(pts)

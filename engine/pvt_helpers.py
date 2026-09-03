"""
PVT lookup table helpers for loading and querying gas property interpolators.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def load_density_interpolator(npz_path):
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
    P_pa = P_bar * 1e5
    T_K = T_degC + 273.15
    pts = np.column_stack([P_pa, T_K])
    return interpolator(pts)

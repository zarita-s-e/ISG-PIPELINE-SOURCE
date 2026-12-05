"""

This module determines the Darcy friction factor for fluid flow inside the 
pipeline. Friction is the primary dissipative mechanism in the momentum 
equation, dominating the pressure drop across long-distance networks.

Context:
Gas flowing through a pipe experiences shear stress against the pipe wall. 
The Darcy friction factor 'f' quantifies this aerodynamic resistance. 
It appears in the convective pressure loss term:
    ΔP_friction = - (f / D) * (1 / 2) * ρ * v² * dx
where D is diameter, ρ is density, and v is flow velocity.

The exact implicit relationship is the Colebrook-White equation. For 
computational speed in transient simulations, we utilize the explicit Haaland 
approximation, which is accurate to within 1.5% of Colebrook.
===============================================================================
"""
from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

import numpy as np
from numba import njit

@njit(cache=True)
def haaland_friction_factor(Re: float, eps_D: float) -> float:
    """
    Computes the Darcy friction factor using the explicit Haaland equation.
    
    This function is JIT-compiled with Numba to machine code, providing 
    significant execution speedups (10-100x) over native Python, which is 
    critical since this is called millions of times during integration.

    Context:
    The calculation bifurcates based on the flow regime:
    1. Quiescent Flow (0 <= Re < 1e-3):
       Returns 0.0 to avoid singular 64/Re division at zero velocity.
    2. Laminar Flow (1e-3 <= Re < 2300):
       Viscous forces dominate inertial forces (Hagen-Poiseuille flow): f = 64 / Re.
    3. Turbulent Flow (Re >= 2300):
       Explicit Haaland approximation to Colebrook-White.
    4. Non-finite Re (NaN or ±Inf):
       Falls back to the fully-rough turbulent Haaland limit rather than
       silently collapsing to f = 0.

    Parameters
    ----------
    Re : float
        The dimensionless Reynolds number (ρ*v*D / μ), representing the ratio 
        of inertial forces to viscous forces.
    eps_D : float
        The dimensionless relative roughness of the pipe wall (ε / D).
        Typical values range from 1e-5 (smooth tubing) to 1e-3 (old steel).

    Returns
    -------
    float
        The dimensionless Darcy friction factor (f).
    """
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1e-7
    term1 = (eps_safe / 3.7)**1.11

    if not np.isfinite(Re):
        f_inv_sqrt_rough = -1.8 * np.log10(term1 + 1e-30)
        return (1.0 / f_inv_sqrt_rough)**2

    r = abs(Re)
    if r < 1e-3:
        return 0.0

    # LAMINAR REGIME
    if r < 2300.0:
        return 64.0 / r

    # TURBULENT REGIME (Haaland Approximation)
    term2 = 6.9 / r
    f_inv_sqrt = -1.8 * np.log10(term1 + term2 + 1e-30)
    return (1.0 / f_inv_sqrt)**2

@njit(cache=True)
def compute_haaland_vectorized(Re: np.ndarray, eps_D: float) -> np.ndarray:
    """
    Vectorized computation of Haaland Darcy friction factor over an array of Reynolds numbers.
    Fully JIT-compiled with Numba to eliminate Python loop overhead per spatial node.

    Non-finite Reynolds entries (NaN or ±Inf) fall back to the fully-rough turbulent
    Haaland limit instead of silently returning f = 0.0.
    """
    f = np.zeros_like(Re, dtype=np.float64)
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1e-7
    term1 = (eps_safe / 3.7)**1.11
    f_inv_sqrt_rough = -1.8 * np.log10(term1 + 1e-30)
    f_rough = (1.0 / f_inv_sqrt_rough)**2
    
    for i in range(len(Re)):
        r = Re[i]
        if not np.isfinite(r):
            f[i] = f_rough
        elif r >= 2300.0:
            term2 = 6.9 / r
            f_inv_sqrt = -1.8 * np.log10(term1 + term2 + 1e-30)
            f[i] = (1.0 / f_inv_sqrt)**2
        elif r >= 1e-3:
            f[i] = 64.0 / r
        else:
            f[i] = 0.0
    return f

DEFAULT_FALLBACK_VISCOSITY_PA_S = 1.2e-5

def create_friction_factor_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    verbose: bool = True,
    roughness_multiplier: float = 1.0
) -> Callable:
    """
    Constructs a vectorized friction factor evaluator for the pipeline.
    
    This factory encapsulates the pipeline geometry (Area, Diameter, Roughness) 
    and handles dynamic viscosity lookup (or constant fallback) with strict
    guards against non-finite/non-positive viscosity or Reynolds inputs so
    turbulent flow (|m_dot| > 0) can never silently collapse to f = 0.

    Parameters
    ----------
    pipeline_config : PipelineConfig
        The geometric configuration of the pipeline.
    fluid_config : FluidConfig
        The fluid configuration, dictating if viscosity is dynamic or constant.
    rho_func : Callable
        A vectorized function to compute density given pressure and temperature.
    verbose : bool, optional
        Whether to print diagnostic setup information to stdout.
    roughness_multiplier : float, optional
        Multiplicative calibration scaling factor applied to pipe wall roughness.

    Returns
    -------
    Callable
        A vectorized function `f(m, p, T)` that returns the friction factor 
        for given arrays of mass flow [kg/s], pressure [Pa], and temperature [K].
    """
    
    A = pipeline_config.area
    D = pipeline_config.diameter
    eps_D = (pipeline_config.roughness * roughness_multiplier) / D
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1e-7
    f_rough_fallback = float((1.0 / (-1.8 * np.log10((eps_safe / 3.7)**1.11 + 1e-30)))**2)

    mu_fallback = (
        float(fluid_config.viscosity)
        if (
            fluid_config.viscosity is not None
            and np.isfinite(fluid_config.viscosity)
            and fluid_config.viscosity > 0.0
        )
        else DEFAULT_FALLBACK_VISCOSITY_PA_S
    )
    
    # Check if a dynamic viscosity function is provided via the PVT grid
    use_variable_viscosity = fluid_config.viscosity_func is not None
    
    if use_variable_viscosity:
        if verbose:
            print("Using variable viscosity from NPZ lookup table.")
        mu_func = fluid_config.viscosity_func
    else:
        if verbose:
            print(f"Using constant viscosity: {mu_fallback:.6e} Pa·s")
        mu_const = mu_fallback
        def mu_func(P, T):
            P = np.atleast_1d(P)
            result = np.full_like(P, mu_const, dtype=float)
            if result.shape == (1,):
                return float(result[0])
            return result

    if verbose:
        print("Using vectorized friction factor computation.")
    
    def friction_func(m, p, T):
        """
        Calculates the friction factor simultaneously for all spatial nodes.
        Vectorized design avoids expensive Python for-loops during integration.
        Guards non-finite/non-positive viscosity and Reynolds numbers so
        non-zero turbulent flow never collapses into f = 0.
        """
        m_arr = np.atleast_1d(np.asarray(m, dtype=np.float64))
        p_arr = np.atleast_1d(np.asarray(p, dtype=np.float64))
        T_arr = np.atleast_1d(np.asarray(T, dtype=np.float64))
        
        mu_raw = np.atleast_1d(np.asarray(mu_func(p_arr, T_arr), dtype=np.float64))
        mu_safe = np.where(np.isfinite(mu_raw) & (mu_raw > 0.0), mu_raw, mu_fallback)
        
        # Absolute Reynolds number: |rho * v * D / mu| = |m| * D / (A * mu)
        Re = np.abs(m_arr) * D / (A * mu_safe)
        
        # Compute friction factor via vectorized JIT kernel
        f = compute_haaland_vectorized(Re, eps_D)

        # Guarantee non-finite outputs never propagate
        if not np.all(np.isfinite(f)):
            f = np.where(np.isfinite(f), f, f_rough_fallback)
        
        # Automatically unpack scalars if the input was not an array
        if f.shape == (1,):
            return float(f[0])
        return f

    return friction_func

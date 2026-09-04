"""
===============================================================================
      _____  ____   ___  ____  _____  ___  ___   _   _ 
     |  ___||  _ \ |_ _|/ ___||_   _||_ _|/ _ \ | \ | |
     | |_   | |_) | | || |      | |   | || | | ||  \| |
     |  _|  |  _ <  | || |___   | |   | || |_| || |\  |
     |_|    |_| \_\|___|\____|  |_|  |___|\___/ |_| \_|
                                                       
                HAALAND FRICTION FACTOR CALCULATIONS           
===============================================================================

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
    1. Laminar Flow (Re < 2300):
       Viscous forces dominate inertial forces. The velocity profile is a 
       perfect parabola (Hagen-Poiseuille flow). The friction factor is exactly 
       f = 64 / Re, independent of pipe roughness.
    2. Turbulent Flow (Re >= 2300):
       Inertial forces dominate, causing chaotic eddies. The sub-layer boundary 
       thickness shrinks, exposing surface asperities (roughness) to the bulk 
       flow. The friction factor depends on both the Reynolds number and the 
       relative roughness (ε/D).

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
    # LAMINAR REGIME
    if Re < 2300:
        return 64.0 / Re

    # TURBULENT REGIME (Haaland Approximation)
    # The term (eps_D / 3.7)^1.11 represents the physical intrusion of wall 
    # roughness elements into the turbulent boundary layer.
    term1 = (eps_D / 3.7)**1.11
    
    # The term 6.9 / Re represents the viscous effects. In fully turbulent 
    # rough pipes (very high Re), this term vanishes and friction becomes 
    # independent of Re.
    term2 = 6.9 / Re
    
    # We add 1e-30 to prevent division by zero or log10(0) exceptions during 
    # extreme numerical excursions by the ODE solver.
    f_inv_sqrt = -1.8 * np.log10(term1 + term2 + 1e-30)
    
    # The Haaland equation solves for 1/√f. Square and invert to isolate f.
    return (1.0 / f_inv_sqrt)**2

def create_friction_factor_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    use_cache: bool = True,
    verbose: bool = True
) -> Callable:
    """
    Constructs a vectorized friction factor evaluator for the pipeline.
    
    This factory encapsulates the pipeline geometry (Area, Diameter, Roughness) 
    and handles dynamic viscosity lookup (or constant fallback) so that the 
    core ODE solver only needs to provide thermodynamic states and mass flows.

    Parameters
    ----------
    pipeline_config : PipelineConfig
        The geometric configuration of the pipeline.
    fluid_config : FluidConfig
        The fluid configuration, dictating if viscosity is dynamic or constant.
    rho_func : Callable
        A vectorized function to compute density given pressure and temperature.
    use_cache : bool, optional
        Legacy flag for caching; vectorized calls typically circumvent this.
    verbose : bool, optional
        Whether to print diagnostic setup information to stdout.

    Returns
    -------
    Callable
        A vectorized function `f(m, p, T)` that returns the friction factor 
        for given arrays of mass flow [kg/s], pressure [Pa], and temperature [K].
    """
    
    A = pipeline_config.area
    D = pipeline_config.diameter
    eps_D = pipeline_config.roughness / D
    
    # Check if a dynamic viscosity function is provided via the PVT grid
    use_variable_viscosity = fluid_config.viscosity_func is not None
    
    if use_variable_viscosity:
        if verbose:
            print("Using variable viscosity from NPZ lookup table.")
        mu_func = fluid_config.viscosity_func
    else:
        if verbose:
            print(f"Using constant viscosity: {fluid_config.viscosity:.6e} Pa·s")
        mu_const = fluid_config.viscosity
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
        """
        # Ensure inputs are NumPy arrays for vectorized operations
        m = np.atleast_1d(m)
        p = np.atleast_1d(p)
        T = np.atleast_1d(T)
        
        rho = rho_func(p, T)
        mu = mu_func(p, T)
        
        f = np.zeros_like(m, dtype=float)
        
        # Velocity derived from mass conservation (v = m / ρA)
        v = m / (rho * A)
        
        # Absolute Reynolds number (friction is symmetric w.r.t flow direction)
        Re = np.abs(rho * v * D / mu)
        
        # We only compute friction where there is meaningful flow to avoid 
        # singularity traps when flow approaches exactly zero.
        valid = (Re >= 1e-3) & np.isfinite(Re) & (rho > 0)
        
        if np.any(valid):
            # Iterate only over valid indices; Numba function handles the math
            for i in np.where(valid)[0]:
                f[i] = haaland_friction_factor(Re[i], eps_D)
        
        # Automatically unpack scalars if the input was not an array
        if f.shape == (1,):
            return float(f[0])
        return f

    return friction_func

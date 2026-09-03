from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

import numpy as np
from numba import njit

@njit(cache=True)  # Numba JIT decorator: compiles this function to machine code for 10-100x speedup
def haaland_friction_factor(Re: float, eps_D: float) -> float:
    """
    Compute Darcy friction factor using Haaland approximation.
    
    WHY WE NEED THIS:
    ----------------
    Gas flowing through a pipe experiences friction with the pipe wall.
    The friction factor 'f' quantifies this resistance. It appears in the
    pressure drop equation:
        ΔP_friction = (f/D) * (L/2) * ρ * v²
    
    HOW WE CALCULATE IT:
    -------------------
    The exact solution (Colebrook equation) is implicit and requires iteration.
    Haaland provides an explicit approximation:
        1/√f = -1.8 * log10[(ε/D/3.7)^1.11 + 6.9/Re]
    
    This is accurate to within 1.5% of Colebrook, which is good enough for
    engineering purposes.
    
    PHYSICAL MEANING:
    ----------------
    - Low Re (< 2300): Laminar flow, friction factor = 64/Re (exact)
    - High Re (> 2300): Turbulent flow, friction depends on both Re and roughness
    - Smooth pipes: friction factor decreases with Re
    - Rough pipes: friction factor becomes independent of Re at very high Re
    
    Args:
        Re: Reynolds number (dimensionless) = ρvD/μ
            - Ratio of inertial forces to viscous forces
            - Re < 2300: laminar flow (smooth, predictable)
            - Re > 4000: turbulent flow (chaotic, higher friction)
        eps_D: Relative roughness (dimensionless) = ε/D
            - ε = absolute roughness [m] (surface imperfection height)
            - D = pipe diameter [m]
            - Typical values: 0.00001 (smooth) to 0.01 (very rough)
    
    Returns:
        f: Darcy friction factor (dimensionless)
           - Used in pressure drop calculations
           - Typical values: 0.01 to 0.05 for gas pipelines
    """
    # STEP 1: Check flow regime
    # --------------------------
    # The flow regime determines which friction model to use.
    # Re < 2300 indicates laminar flow, where viscous forces dominate.
    if Re < 2300:
        # LAMINAR FLOW CASE:
        # For laminar flow in a circular pipe, we have an exact analytical solution
        # from the Hagen-Poiseuille equation. The friction factor is simply:
        #   f = 64/Re
        # 
        # DERIVATION: From force balance in fully developed laminar flow,
        # the velocity profile is parabolic: v(r) = v_max(1 - r²/R²)
        # Integrating this gives the pressure drop, which leads to f = 64/Re
        return 64.0 / Re

    # STEP 2: Turbulent flow - use Haaland approximation
    # ---------------------------------------------------
    # For Re ≥ 2300, the flow is turbulent (or transitional).
    # The Haaland equation is:
    #   1/√f = -1.8 * log10[(ε/D/3.7)^1.11 + 6.9/Re]
    # 
    # Let's break this down into parts for clarity:
    
    # PART A: Roughness contribution
    # The term (ε/D / 3.7)^1.11 represents the effect of pipe wall roughness.
    # - 3.7 is an empirical constant from the Colebrook equation
    # - The exponent 1.11 is Haaland's optimization for better accuracy
    # - For smooth pipes (ε/D ≈ 0), this term → 0, so friction depends only on Re
    # - For rough pipes (ε/D large), this term dominates at high Re
    term1 = (eps_D / 3.7)**1.11
    
    # PART B: Reynolds number contribution
    # The term 6.9/Re represents the viscous effect.
    # - At low Re (transitional regime), this term is large → higher friction
    # - At high Re (fully turbulent), this term → 0 → friction depends on roughness
    # - The constant 6.9 is another empirical coefficient from Haaland's fit
    term2 = 6.9 / Re
    
    # STEP 3: Combine terms and calculate friction factor
    # ----------------------------------------------------
    # The Haaland formula states: 1/√f = -1.8 * log10(term1 + term2)
    # We compute the right-hand side to get 1/√f, then invert to get f.
    
    # Add a tiny epsilon (1e-30) to prevent log10(0) if both terms are zero.
    # This can happen in edge cases with very high Re and smooth pipes.
    # The epsilon is so small it doesn't affect the result but prevents crashes.
    f_inv_sqrt = -1.8 * np.log10(term1 + term2 + 1e-30)
    
    # STEP 4: Invert to get the friction factor
    # ------------------------------------------
    # We have f_inv_sqrt = 1/√f
    # Therefore: √f = 1/f_inv_sqrt
    # And finally: f = (1/f_inv_sqrt)²
    return (1.0 / f_inv_sqrt)**2

def create_friction_factor_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    use_cache: bool = True,
    verbose: bool = True
) -> Callable:
    """Create friction factor function with optional caching."""
    
    A = pipeline_config.area
    D = pipeline_config.diameter
    eps_D = pipeline_config.roughness / D
    
    # Determine if we have variable viscosity
    use_variable_viscosity = fluid_config.viscosity_func is not None
    
    if use_variable_viscosity:
        if verbose:
            print("Using variable viscosity from NPZ lookup table.")
        mu_func = fluid_config.viscosity_func
    else:
        if verbose:
            print(f"Using constant viscosity: {fluid_config.viscosity:.6e} Pa·s")
        mu_const = fluid_config.viscosity
        # Vectorized constant viscosity function
        def mu_func(P, T):
            P = np.atleast_1d(P)
            result = np.full_like(P, mu_const, dtype=float)
            if result.shape == (1,):
                return float(result[0])
            return result

    # Always use vectorized version (cache not effective for vectorized calls)
    if verbose:
        print("Using vectorized friction factor computation.")
    
    def friction_func(m, p, T):
        """
        Vectorized friction factor function.
        Supports both scalar and array inputs.
        """
        # Convert to arrays for uniform processing
        m = np.atleast_1d(m)
        p = np.atleast_1d(p)
        T = np.atleast_1d(T)
        
        # Get properties (vectorized)
        rho = rho_func(p, T)
        mu = mu_func(p, T)
        
        # Initialize result array
        f = np.zeros_like(m, dtype=float)
        
        # Calculate velocity
        v = m / (rho * A)
        
        # Calculate Reynolds number
        Re = np.abs(rho * v * D / mu)
        
        # Vectorized friction factor calculation
        # Only compute where Re is significant
        valid = (Re >= 1e-3) & np.isfinite(Re) & (rho > 0)
        
        if np.any(valid):
            # For valid Reynolds numbers, compute friction factor
            for i in np.where(valid)[0]:
                f[i] = haaland_friction_factor(Re[i], eps_D)
        
        # Return scalar if input was scalar
        if f.shape == (1,):
            return float(f[0])
        return f

    return friction_func

"""
==================================================================================
TRANSIENT GAS PIPELINE FLOW SIMULATOR (NON-ISOTHERMAL)
==================================================================================

This module simulates transient (time-dependent) flow of natural gas through
a pipeline. It solves the fundamental conservation equations of mass and momentum
to predict how pressure and flow rate change over time in response to boundary
condition changes.

PHYSICS BACKGROUND:
-------------------
Gas flow in pipelines is governed by two fundamental conservation laws:

1. MASS CONSERVATION (Continuity Equation):
   ∂ρ/∂t + ∂(ρv)/∂x = 0

   Physical meaning: The rate of change of gas density at a point equals
   the net flow of mass into that point. If more gas flows in than out,
   the density increases (pressure rises).

2. MOMENTUM CONSERVATION:
   ∂(ρv)/∂t + ∂(ρv²)/∂x = -∂P/∂x - f·ρv²/(2D) - ρg·sin(θ)

   Physical meaning: The rate of change of momentum equals the net force
   from pressure gradients, friction, and gravity.

MODELING APPROACH:
------------------
We use a "Method of Lines" discretization with a staggered grid:
- Pipeline divided into N nodes (spatial discretization)
- State variables:
    - Pressure (P) defined at N nodes (i = 0...N-1)
    - Mass Flow (m) defined on N-1 segments *between* nodes (j = 0...N-2)
- Time integration using a standard ODE solver (temporal discretization)

This creates a system of 2N-1 ordinary differential equations (ODEs):
- N pressure equations (one per node, from Mass Conservation)
    dP[i]/dt = f(m[i-1], m[i])
- N-1 momentum equations (one per segment, from Momentum Conservation)
    dm[j]/dt = g(P[j], P[j+1], m[j])

TEMPERATURE MODEL:
------------------
This model is NON-ISOTHERMAL. It uses a data-driven temperature profile along
the pipeline that can vary with time. The temperature is *prescribed* (not 
solved for via an energy equation) based on time-dependent inlet and outlet 
temperatures and a learned shape from real temperature data:
    T(x, t) = T_inlet(t) + f(x/L) * (T_outlet(t) - T_inlet(t))
    
where f(x/L) is a PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) 
interpolator trained on actual temperature profile data. This captures the 
non-linear temperature distribution that occurs due to:
    - Non-uniform heat transfer along the pipe
    - Boundary layer effects near inlet/outlet  
    - Soil thermal property variations

All gas properties (density, viscosity, etc.) are evaluated at this
local, time-dependent temperature.

KEY ASSUMPTIONS:
----------------
1. Prescribed non-linear temperature profile T(x, t) using learned shape.
2. Single-phase gas flow.
3. Horizontal or constant slope pipeline.
4. Rigid pipe walls (no fluid-structure interaction).
5. Friction factor is based on quasi-steady state (Haaland correlation).

PERFORMANCE OPTIMIZATIONS:
--------------------------
This module uses Numba JIT compilation for significant performance improvements:
- @njit decorators on friction factor calculations (haaland_friction_factor)
- JIT-compiled kernels for mass/momentum conservation loops
- Parallel execution for line pack computation (compute_line_pack_kernel)
- Cached compilation for faster subsequent runs

Expected speedup: 2-10x depending on problem size and hardware.
First run will be slower due to JIT compilation overhead.

AUTHOR: ISG HRM TECH-PUITS ZARITA Salah Eddine
DATE: November 2025 (Original)
MODIFIED: November 2025 (Added non-isothermal model + Numba optimizations)
==================================================================================
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, brentq
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import CoolProp.CoolProp as CP
from functools import lru_cache
from typing import Tuple, Callable, Optional
import time
import seaborn as sns
import os
from scipy.interpolate import RegularGridInterpolator
import math
import pandas as pd
from pathlib import Path
import json
from numba import njit, prange
import joblib

# ==================================================================================
# TEMPERATURE SHAPE MODEL
# ==================================================================================
# Load the learned temperature shape model (PCHIP interpolator)
# This model was trained on real temperature profile data and captures
# the non-linear temperature distribution along the pipeline.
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

# ==================================================================================
# SECTION 1: CONFIGURATION DATA STRUCTURES (extracted to data_structures.py)
# ==================================================================================
from engine.data_structures import (
    DataFilesConfig,
    PipelineConfig,
    FluidConfig,
    OperatingConditions,
    SimulationConfig,
    BoundaryConditions,
)

# ==================================================================================
# SECTION 2: BOUNDARY CONDITION BUILDERS (extracted to boundary_conditions.py)
# ==================================================================================
from engine.boundary_conditions import (
    create_step_boundary_condition,
    create_temperature_boundary_condition,
    create_constant_boundary_condition,
    create_constant_temperature_boundary_condition,
    create_shutoff_boundary_condition,
    create_boundary_conditions_from_schedule,
)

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


# ==================================================================================
# SECTION 3: GAS PROPERTIES MODULE
# ==================================================================================
# Gas properties (density, compressibility) are functions of pressure and temperature.
# For real gases, these relationships are complex and require equation-of-state models.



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


# ==================================================================================
# ==================================================================================
# Friction factor quantifies wall shear stress that opposes flow.
# It depends on Reynolds number (flow regime) and relative roughness.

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


# ==================================================================================
# SECTION 4B: NUMBA-OPTIMIZED HELPER FUNCTIONS
# ==================================================================================
# These JIT-compiled functions accelerate the most computationally intensive loops.

@njit(cache=True)
def compute_pressure_profile_marching(
    p_in: float,
    m_try: float,
    T_nodes_ss: np.ndarray,
    dz_array: np.ndarray,
    rho_values: np.ndarray,  # Pre-computed for efficiency
    f_values: np.ndarray,    # Pre-computed friction factors
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray:
    """
    JIT-compiled pressure marching for steady-state solver.
    
    This is the computational kernel extracted from steady-state solver
    for Numba acceleration.
    
    Args:
        p_in: Inlet pressure [Pa]
        m_try: Trial mass flow rate [kg/s]
        T_nodes_ss: Temperature at each node [K]
        dz_array: Elevation change per segment [m]
        rho_values: Pre-computed density at each segment [kg/m³]
        f_values: Pre-computed friction factor at each segment [-]
        A: Pipe cross-sectional area [m²]
        D: Pipe diameter [m]
        dx: Segment length [m]
        g: Gravitational acceleration [m/s²]
    
    Returns:
        p_profile: Pressure at each node [Pa]
    """
    N = len(T_nodes_ss)
    p_profile = np.zeros(N)
    p_profile[0] = p_in
    
    for i in range(1, N):
        rho_avg = rho_values[i - 1]
        f = f_values[i - 1]
        dz_i = dz_array[i - 1]
        
        if rho_avg <= 0 or not np.isfinite(rho_avg):
            p_profile[i] = np.nan
            continue
        
        v = m_try / (rho_avg * A) if rho_avg * A != 0 else 0.0
        
        # Frictional and gravitational pressure drops
        dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx
        dp_gravity = -rho_avg * g * dz_i
        
        p_profile[i] = p_profile[i - 1] + dp_friction + dp_gravity
    
    return p_profile


@njit(cache=True)  # JIT compilation for 5-10x speedup on this critical loop
def compute_mass_conservation_derivatives(
    p: np.ndarray,
    m: np.ndarray,
    m_in: float,
    m_out: float,
    T_nodes: np.ndarray,
    capacitance_values: np.ndarray
) -> np.ndarray:
    """
    Compute pressure time derivatives from MASS CONSERVATION equation.
    
    PHYSICAL PRINCIPLE:
    -------------------
    Mass conservation states that the rate of mass accumulation in a control
    volume equals the net mass flow into that volume:
        dM/dt = ṁ_in - ṁ_out
    
    For a gas, mass M = ρ * V, where ρ depends on pressure (equation of state).
    For small changes: dM/dt = (dρ/dP) * V * dP/dt
    
    Combining these:
        (dρ/dP) * V * dP/dt = ṁ_in - ṁ_out
    
    Rearranging:
        dP/dt = (ṁ_in - ṁ_out) / C
    
    where C = (dρ/dP) * V is the "capacitance" of the control volume.
    
    STAGGERED GRID IMPLEMENTATION:
    ------------------------------
    - Pressures P[i] are defined at N nodes (i = 0, 1, ..., N-1)
    - Mass flows m[j] are defined at N-1 segment centers (j = 0, 1, ..., N-2)
    - For each node i, we need to determine:
        * Inflow: mass flow from the segment to the left
        * Outflow: mass flow to the segment on the right
    
    BOUNDARY CONDITIONS:
    -------------------
    - Node 0 (inlet): inflow comes from boundary condition m_in
    - Node N-1 (outlet): outflow goes to boundary condition m_out
    - Internal nodes: inflow = m[i-1], outflow = m[i]
    
    Args:
        p: Pressure at nodes [Pa] - array of length N
        m: Mass flow in segments [kg/s] - array of length N-1
        m_in: Inlet mass flow boundary condition [kg/s]
        m_out: Outlet mass flow boundary condition [kg/s]
        T_nodes: Temperature at nodes [K] - array of length N
        capacitance_values: Pre-computed capacitance at each node [kg/Pa]
                           C[i] = V[i] * (dρ/dP)[i] - array of length N
    
    Returns:
        dpdt: Pressure time derivatives [Pa/s] - array of length N
              This is the result of the mass conservation equation
    """
    # SETUP: Determine array dimensions
    # ----------------------------------
    # N = number of pressure nodes (control volumes)
    # nM = number of mass flow segments (always N-1 for staggered grid)
    N = len(p)      # Total number of nodes along the pipeline
    nM = len(m)     # Total number of segments = N - 1
    
    # Initialize the output array
    # We will compute dP/dt for each of the N nodes
    dpdt = np.zeros(N)
    
    # MAIN LOOP: Apply mass conservation at each node
    # ------------------------------------------------
    # We iterate through each node (control volume) and compute its pressure
    # time derivative based on net mass flow.
    for i in range(N):
        # STEP 1: Determine the INFLOW to node i
        # ---------------------------------------
        # The inflow comes from the segment to the LEFT of this node.
        # 
        # Special case: i = 0 (first node, inlet)
        #   - There is no segment to the left (no m[-1])
        #   - The inflow is prescribed by the inlet boundary condition
        #   - Use m_in from the boundary condition
        # 
        # General case: i > 0 (internal or outlet node)
        #   - The inflow comes from segment (i-1)
        #   - Use m[i-1] as the inflow
        if i == 0:
            # INLET NODE: Use boundary condition
            # This is the mass flow entering the pipeline from the compressor,
            # production facility, or upstream pipeline
            inflow = m_in
        else:
            # INTERNAL/OUTLET NODES: Use upstream segment flow
            # The segment to our left is segment (i-1), which connects
            # nodes (i-1) and i. The flow in this segment is m[i-1].
            inflow = m[i - 1]
        
        # STEP 2: Determine the OUTFLOW from node i
        # -----------------------------------------
        # The outflow goes to the segment to the RIGHT of this node.
        # 
        # Special case: i = nM = N-1 (last node, outlet)
        #   - There is no segment to the right (no m[N-1])
        #   - The outflow is prescribed by the outlet boundary condition
        #   - Use m_out from the boundary condition
        # 
        # General case: i < nM (inlet or internal node)
        #   - The outflow goes to segment i
        #   - Use m[i] as the outflow
        if i == nM:
            # OUTLET NODE: Use boundary condition
            # This is the mass flow leaving the pipeline to customers,
            # storage, or downstream pipeline
            outflow = m_out
        else:
            # INLET/INTERNAL NODES: Use downstream segment flow
            # The segment to our right is segment i, which connects
            # nodes i and (i+1). The flow in this segment is m[i].
            outflow = m[i]
        
        # STEP 3: Apply mass conservation equation
        # -----------------------------------------
        # The mass conservation equation in discrete form is:
        #   dP[i]/dt = (inflow - outflow) / C[i]
        # 
        # PHYSICAL INTERPRETATION:
        # - If inflow > outflow: gas accumulates → density increases → pressure rises
        #   Result: dP/dt > 0 (pressure increasing)
        # 
        # - If inflow < outflow: gas depletes → density decreases → pressure drops
        #   Result: dP/dt < 0 (pressure decreasing)
        # 
        # - If inflow = outflow: steady state → no accumulation
        #   Result: dP/dt = 0 (pressure constant)
        # 
        # The capacitance C[i] determines how much pressure changes for a given
        # mass imbalance. Large C means the node can absorb flow imbalances with
        # small pressure changes (like a large tank). Small C means pressure
        # responds quickly to flow changes (like a small volume).
        
        # Get the capacitance for this node
        # C[i] = V[i] * (dρ/dP)[i] has units [m³] * [kg/m³/Pa] = [kg/Pa]
        C_local = capacitance_values[i]
        
        # Calculate the pressure time derivative
        # Net mass flow [kg/s] divided by capacitance [kg/Pa] gives [Pa/s]
        dpdt[i] = (inflow - outflow) / C_local
    
    # Return the pressure time derivatives for all nodes
    # This array will be used by the ODE solver to update pressures
    return dpdt


@njit(cache=True)  # JIT compilation for 5-10x speedup on this critical loop
def compute_momentum_derivatives(
    p: np.ndarray,
    m: np.ndarray,
    T_nodes: np.ndarray,
    rho_values: np.ndarray,
    f_values: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    g: float = 9.80665
) -> np.ndarray:
    """
    Compute mass flow time derivatives from MOMENTUM CONSERVATION equation.
    
    PHYSICAL PRINCIPLE:
    -------------------
    Newton's second law for fluid motion states:
        Force = Rate of change of momentum
    
    For a control volume in a pipe segment:
        F_pressure + F_friction + F_gravity = d(momentum)/dt
    
    In mathematical form:
        A*dx * dm/dt = A*(P_upstream - P_downstream) - F_friction - F_gravity
    
    Dividing by segment volume:
        dm/dt = (A/dx) * [ΔP - ΔP_friction - ΔP_gravity]
    
    THREE FORCES ACT ON THE GAS:
    -----------------------------
    1. PRESSURE FORCE (driving force):
       - High pressure upstream pushes the gas forward
       - F_pressure = A * (P[i] - P[i+1])
       - Positive ΔP accelerates flow; negative ΔP decelerates flow
    
    2. FRICTION FORCE (retarding force):
       - Wall shear stress opposes motion
       - ΔP_friction = (f/D) * (dx/2) * ρ * v²
       - Always opposes flow direction (dissipates energy)
    
    3. GRAVITY FORCE (can be driving or retarding):
       - Weight component along pipe axis
       - ΔP_gravity = ρ * g * Δz
       - Uphill (Δz > 0): retards flow (pressure drop)
       - Downhill (Δz < 0): accelerates flow (pressure gain)
    
    STAGGERED GRID IMPLEMENTATION:
    ------------------------------
    - Mass flows m[j] are defined at N-1 segment centers (j = 0, 1, ..., N-2)
    - Pressures P[i] are defined at N nodes (i = 0, 1, ..., N-1)
    - For segment j, the pressure difference is P[j] - P[j+1]
      (pressure at upstream node minus pressure at downstream node)
    
    Args:
        p: Pressure at nodes [Pa] - array of length N
        m: Mass flow in segments [kg/s] - array of length N-1
        T_nodes: Temperature at nodes [K] - array of length N
        rho_values: Pre-computed density at segment centers [kg/m³] - length N-1
        f_values: Pre-computed friction factors at segments [-] - length N-1
        dz_array: Elevation change per segment [m] - length N-1
                  Positive = uphill, negative = downhill
        A: Pipe cross-sectional area [m²]
        D: Pipe diameter [m]
        dx: Segment length [m]
        g: Gravitational acceleration [m/s²] = 9.80665
    
    Returns:
        dmdt: Mass flow time derivatives [kg/s²] - array of length N-1
              This is the result of the momentum conservation equation
    """
    # SETUP: Determine array dimensions and constants
    # ------------------------------------------------
    # nM = number of mass flow segments (always N-1 for staggered grid)
    nM = len(m)  # Total number of segments
    
    # Initialize the output array
    # We will compute dm/dt for each of the N-1 segments
    dmdt = np.zeros(nM)
    
    # Pre-compute the constant factor (A/dx) that appears in momentum equation
    # This is the inverse of the segment "inertance" (mass per unit area)
    # Units: [m²]/[m] = [m]
    # In the equation dm/dt = (A/dx) * [forces], this converts force to
    # rate of change of mass flow
    inv_L_seg = A / dx
    
    # MAIN LOOP: Apply momentum conservation to each segment
    # -------------------------------------------------------
    # We iterate through each segment and compute its mass flow time derivative
    # based on the net force acting on the gas in that segment
    for i in range(nM):
        # Get pre-computed density for this segment
        # This was calculated at the segment center using average pressure and temperature
        rho_avg = rho_values[i]
        
        # SAFETY CHECK: Validate physical state
        # --------------------------------------
        # Density must be positive and finite for physical validity
        # If density is invalid (NaN, infinite, or negative), we cannot
        # proceed with calculations for this segment
        if not np.isfinite(rho_avg) or rho_avg <= 0:
            # Invalid state: freeze this segment (set dm/dt = 0)
            # This prevents the simulation from crashing due to unphysical states
            # In practice, this rarely happens if the simulation is properly initialized
            dmdt[i] = 0.0
            continue  # Skip to next segment
        
        # Get pre-computed friction factor for this segment
        # f is dimensionless and typically ranges from 0.01 to 0.05
        f = f_values[i]
        
        # Get elevation change for this segment
        # dz > 0: uphill (elevation increases)
        # dz < 0: downhill (elevation decreases)
        # dz = 0: horizontal
        dz_i = dz_array[i]
        
        # STEP 1: Calculate FRICTION PRESSURE DROP
        # -----------------------------------------
        # The friction force opposes flow and causes pressure drop.
        # Derivation from Darcy-Weisbach equation:
        #   ΔP_friction = f * (L/D) * (ρv²/2)
        # 
        # We express this in terms of mass flow m instead of velocity v.
        # Since v = m/(ρ*A), we have:
        #   v² = m²/(ρ²*A²)
        # 
        # Substituting:
        #   ΔP_friction = f * (dx/D) * (ρ/2) * [m²/(ρ²*A²)]
        #               = f * (dx/D) * m² / (2*ρ*A²)
        # 
        # We also need to preserve the sign: friction always opposes flow.
        # If flow is positive (m > 0), friction creates a positive pressure drop.
        # If flow is negative (m < 0), friction still opposes it.
        # Hence we use: m * |m| = m * abs(m) to preserve sign and quadratic nature
        friction_term = (f * dx) / (2.0 * D * rho_avg * A**2) * m[i] * abs(m[i])
        
        # STEP 2: Calculate GRAVITY PRESSURE DROP
        # ----------------------------------------
        # Gravity creates a pressure change due to the weight of the gas column.
        # For a segment with elevation change dz:
        #   ΔP_gravity = ρ * g * dz
        # 
        # PHYSICAL INTERPRETATION:
        # - If dz > 0 (uphill): gravity creates additional pressure drop
        #   → harder to push gas uphill → positive pressure loss
        # - If dz < 0 (downhill): gravity assists flow
        #   → easier to push gas downhill → negative pressure loss (pressure gain)
        # - If dz = 0 (horizontal): no gravity effect
        gravity_term = rho_avg * g * dz_i
        
        # STEP 3: Apply momentum conservation equation
        # ---------------------------------------------
        # The momentum equation in discrete form is:
        #   dm[i]/dt = (A/dx) * [P[i] - P[i+1] - ΔP_friction - ΔP_gravity]
        # 
        # PHYSICAL INTERPRETATION:
        # The net force on the segment is:
        #   - Pressure force: P[i] - P[i+1] (upstream minus downstream)
        #   - Minus friction loss: -ΔP_friction (always opposes flow)
        #   - Minus gravity loss: -ΔP_gravity (uphill = loss, downhill = gain)
        # 
        # This net force accelerates or decelerates the gas in the segment.
        # 
        # Examples:
        # 1. If P[i] > P[i+1] + friction + gravity:
        #    → Net force is positive → flow accelerates → dm/dt > 0
        # 
        # 2. If P[i] < P[i+1] + friction + gravity:
        #    → Net force is negative → flow decelerates → dm/dt < 0
        # 
        # 3. If P[i] = P[i+1] + friction + gravity:
        #    → Forces balanced → steady state → dm/dt = 0
        dmdt[i] = inv_L_seg * (p[i] - p[i + 1] - friction_term - gravity_term)
    
    # Return the mass flow time derivatives for all segments
    # This array will be used by the ODE solver to update mass flows
    return dmdt


@njit(cache=True, parallel=True)
def compute_line_pack_kernel(
    p_solution: np.ndarray,
    rho_grid: np.ndarray,  # Pre-computed densities [N × T]
    V_node: float
) -> np.ndarray:
    """
    JIT-compiled parallel line pack computation.
    
    Args:
        p_solution: Pressure at nodes over time [N × T]
        rho_grid: Pre-computed densities at nodes over time [N × T]
        V_node: Volume of each node's control volume [m³]
    
    Returns:
        pack: Total line pack at each time [T] [kg]
    """
    N, n_times = p_solution.shape
    pack = np.zeros(n_times)
    
    for j in prange(n_times):
        total_mass = 0.0
        for i in range(N):
            rho_i = rho_grid[i, j]
            if np.isfinite(rho_i):
                total_mass += rho_i * V_node
        pack[j] = total_mass
    
    return pack


# ==================================================================================
# SECTION 5: STEADY-STATE SOLVER
# ==================================================================================
# Before running transient simulation, we need a consistent initial condition.
# Steady state means ∂/∂t = 0, so pressure and flow don't change with time.
def solve_steady_state(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    rho_func: Callable,
    friction_func: Callable,
    g: float = 9.80665
) -> np.ndarray:
    """
    Robust steady-state solver (improved bracketing + fallback optimizer).
    Replaces earlier implementation to avoid brentq ValueError when residuals
    at bracket endpoints have the same sign.
    """

    from scipy.optimize import brentq, minimize_scalar  # local imports to avoid changing module top imports

    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    dz = pipeline_config.dz  # array (n_nodes-1) or scalar fallback
    D = pipeline_config.diameter
    L = pipeline_config.length

    # Get steady-state boundary conditions
    m_flow_guess = operating_cond.mass_flow
    p_in = operating_cond.p_inlet
    p_out_target = operating_cond.p_outlet
    T_in = operating_cond.T_inlet
    T_out = operating_cond.T_outlet

    # Temperature profile at nodes (steady-state)
    x_nodes = np.linspace(0, L, N)
    T_nodes_ss = temperature_profile(x_nodes, 0, L, T_in, T_out)

    # -------------------------------------------------------------------------
    # INNER SOLVER: marching to compute pressure profile for a given mass flow
    # -------------------------------------------------------------------------
    def pressure_profile_for_mass(m_try: float) -> np.ndarray:
        # Enforce non-negative (mass flow magnitude)
        if not np.isfinite(m_try) or m_try < 0:
            return np.full(N, np.nan)

        p_profile = np.zeros(N)
        p_profile[0] = p_in  # inlet BC

        for i in range(1, N):
            p_prev = p_profile[i - 1]
            T_avg = 0.5 * (T_nodes_ss[i - 1] + T_nodes_ss[i])

            # initial guess for average pressure on the segment
            p_avg_guess = p_prev

            # small fixed-point iteration to get consistent rho/f
            for _ in range(4):
                try:
                    rho_avg = rho_func(p_avg_guess, T_avg)
                except Exception:
                    return np.full(N, np.nan)

                if not np.isfinite(rho_avg) or rho_avg <= 0:
                    return np.full(N, np.nan)

                dz_i = dz[i - 1] if hasattr(dz, "__len__") and len(dz) == N - 1 else dz
                dx_i = dx if np.isscalar(dx) else dx[i - 1] if hasattr(dx, "__len__") and len(dx) == N - 1 else dx

                f = friction_func(m_try, p_avg_guess, T_avg)
                v = m_try / (rho_avg * A) if rho_avg * A != 0 else 0.0

                # frictional and gravitational pressure drops (signed)
                dp_friction = -f / (2.0 * D) * rho_avg * v**2 * dx_i
                dp_gravity = -rho_avg * g * dz_i

                p_current = p_prev + dp_friction + dp_gravity

                # update average guess
                p_avg_guess = 0.5 * (p_prev + p_current)

            p_profile[i] = p_current

        return p_profile

    # -------------------------------------------------------------------------
    # Residual: outlet pressure difference for a given mass flow
    # -------------------------------------------------------------------------
    def downstream_pressure_residual(m_try: float) -> float:
        p_profile = pressure_profile_for_mass(m_try)
        if not np.all(np.isfinite(p_profile)):
            # Return large signed residual so bracketing logic can act
            return 1e8 if m_try > 0 else -1e8
        return p_profile[-1] - p_out_target

    # -------------------------------------------------------------------------
    # Robust bracketing strategy
    # -------------------------------------------------------------------------
    # sensible lower bound (avoid zero which can cause divisions)
    m_min_candidate = max(1e-6, 0.001 * max(1.0, abs(m_flow_guess)))
    # expand upper bound relative to guess, but cap to a very large number to avoid runaway
    m_max_candidate = max(1e3, max(10.0, abs(m_flow_guess) * 100.0))

    # sample a grid to search for sign changes
    m_grid = np.linspace(m_min_candidate, m_max_candidate, 300)
    resid_grid = []
    for mm in m_grid:
        try:
            resid_grid.append(float(downstream_pressure_residual(mm)))
        except Exception:
            resid_grid.append(np.nan)

    # search for an interval where residual changes sign
    bracket_found = False
    for i in range(len(m_grid) - 1):
        r1 = resid_grid[i]
        r2 = resid_grid[i + 1]
        if not np.isfinite(r1) or not np.isfinite(r2):
            continue
        if r1 == 0.0:
            m_solution = m_grid[i]
            bracket_found = True
            break
        if r1 * r2 < 0:
            m_low = m_grid[i]
            m_high = m_grid[i + 1]
            bracket_found = True
            break

    # If bracket found, use brentq on that bracket
    if bracket_found:
        try:
            m_solution = brentq(downstream_pressure_residual, m_low, m_high, xtol=1e-6, maxiter=200)
        except ValueError as e:
            # rare: brentq still failed despite sign change; fall back to minimizer
            bracket_found = False

    # If no bracket or brentq failed, fall back to minimize absolute residual
    if not bracket_found:
        # find the candidate with smallest absolute residual and try local bracketing around it
        abs_res = np.array([np.abs(rr) if np.isfinite(rr) else np.inf for rr in resid_grid])
        idx_min = int(np.nanargmin(abs_res))
        m_best_guess = float(m_grid[idx_min])
        r_best = float(resid_grid[idx_min]) if np.isfinite(resid_grid[idx_min]) else np.inf

        # Try a bounded scalar minimization to get the best mass_flow
        try:
            res = minimize_scalar(
                lambda mm: abs(downstream_pressure_residual(mm)),
                bounds=(m_min_candidate, m_max_candidate),
                method='bounded',
                options={'maxiter': 200}
            )
            m_solution = float(res.x)
            r_at_solution = downstream_pressure_residual(m_solution)
            # tolerance for outlet residual (Pa). Accept if residual small enough.
            tol_pa = max(1e2, 1e-4 * abs(p_out_target))  # e.g., at least 100 Pa or 0.01% of p_out
            if abs(r_at_solution) > tol_pa:
                # If minimizer couldn't reach acceptable residual, raise informative error
                min_res_val = float(res.fun)
                raise RuntimeError(
                    "Steady-state root not found by bracketing. "
                    f"Minimum achievable outlet residual = {min_res_val:.2e} Pa (at m={m_solution:.6g} kg/s). "
                    "Please check elevation profile, boundary pressures, or initial mass_flow guess."
                )
        except Exception as e:
            # Give a helpful diagnostic if everything fails
            # compute endpoints residuals for user diagnostics
            r_low = downstream_pressure_residual(m_min_candidate)
            r_high = downstream_pressure_residual(m_max_candidate)
            raise RuntimeError(
                "Steady-state solver failed to find a root. "
                f"Scanned m in [{m_min_candidate:.6g}, {m_max_candidate:.6g}]. "
                f"Residuals: r({m_min_candidate:.6g})={r_low:.2e}, r({m_max_candidate:.6g})={r_high:.2e}. "
                "This usually means the outlet pressure cannot be reached with any reasonable flow given the elevation or BCs. "
                "Check elevation data and pressure boundary conditions."
            ) from e

    # Final pressure profile at solution mass flow
    p_steady = pressure_profile_for_mass(m_solution)
    if not np.all(np.isfinite(p_steady)):
        raise RuntimeError("Steady-state solver returned non-finite pressures at the computed mass flow.")

    operating_cond.mass_flow = float(m_solution)
    print(f"  ✓ Steady-state solved: ṁ = {float(m_solution):.2f} kg/s | P: {p_steady[0]/1e5:.1f}→{p_steady[-1]/1e5:.1f} bar")

    return p_steady



# ==================================================================================
# SECTION 6: TRANSIENT SIMULATION MODULE
# ==================================================================================
# The transient simulation solves the time-dependent conservation equations.

def create_capacitance_function(
    pipeline_config: PipelineConfig,
    drho_dp_func: Callable,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None
) -> Callable:
    """
    Create capacitance function for mass conservation equation.

    PHYSICAL MEANING OF CAPACITANCE:
    ---------------------------------
    Capacitance C relates pressure change to net mass flow:
        dP/dt = (ṁ_in - ṁ_out) / C

    DERIVATION:
    C = (dρ/dP)_T · V_node
    C = (dρ/dP)_T · (A·dx)

    Args:
        pipeline_config: Pipeline geometry
        drho_dp_func: Function returning dρ/dP(P, T)

    Returns:
        Function C(p, T) returning capacitance [kg/Pa]
    """
    A = pipeline_config.area
    dx = pipeline_config.dx

    def capacitance_func(p, T, kc_override=None):
        """
        Vectorized capacitance function.
        Supports both scalar and array inputs.
        """
        # Standard scalar multiplier
        k_val = kc_multiplier
        
        # Override with adaptive model if provided
        if kc_model and 'normalization' in kc_model:
            try:
                # 1. Extract feature values (System-wide averages)
                features = {}
                features['pressure'] = np.mean(p) / 1e5  # Model expected bar
                features['temperature'] = np.mean(T) - 273.15 # Model expected degC
                features['net_flow'] = 0.0 # Will be updated in RHS if available
                # Note: dp_dt and net_flow are more robustly handled in RHS wrapper
                
                # 2. Evaluate model: kc = k0 + Σ beta_i * norm(f_i)
                norm = kc_model['normalization']
                coeffs = kc_model['coefficients']
                k_adaptive = kc_model.get('k0_base', 1.0)
                
                for fname, beta in coeffs.items():
                    if fname in features:
                        f_val = features[fname]
                        f_mean = norm.get(f"{fname}_mean", 0.0)
                        f_std = norm.get(f"{fname}_std", 1.0)
                        f_norm = (f_val - f_mean) / f_std if f_std > 0 else 0.0
                        k_adaptive += beta * f_norm
                
                # Apply result if valid
                if np.isfinite(k_adaptive) and k_adaptive > 0.01:
                    k_val = k_adaptive
            except Exception:
                pass # Fallback to scalar
        
        drho_dp = drho_dp_func(p, T)
        
        # Handle vectorized case
        drho_dp = np.atleast_1d(drho_dp)
        
        # Replace non-finite or non-positive values
        drho_dp = np.where((np.isfinite(drho_dp) & (drho_dp > 0)), drho_dp, 1e-10)
        
        # Immediate override from RHS if provided (highest priority)
        if kc_override is not None:
            k_val = kc_override
                
        result = k_val * A * dx * drho_dp
        
        # Return scalar if input was scalar
        if result.shape == (1,):
            return float(result[0])
        return result

    return capacitance_func


def create_rhs_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    boundary_conditions: BoundaryConditions,
    rho_func: Callable,
    friction_func: Callable,
    capacitance_func: Callable,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None,
    g: float = 9.80665
) -> Callable:
    """
    Create right-hand side function for the ODE system.

    GOVERNING EQUATIONS (NON-ISOTHERMAL):
    -------------------------------------
    We have 2N-1 state variables in a vector 'y':
    - N pressures: P[0], P[1], ..., P[N-1] at nodes
    - N-1 mass flows: m[0], m[1], ..., m[N-2] between nodes

    The ODE solver needs a function that computes dy/dt = f(t, y).
    
    At each time 't', we first compute the temperature profile T(x, t).

    1. MASS CONSERVATION at each node i (yields dP[i]/dt):
       T_node_i = T(x_i, t)
       C[i] = C(P[i], T_node_i)
       dP[i]/dt = (ṁ_in[i] - ṁ_out[i]) / C[i]

    2. MOMENTUM CONSERVATION for each segment j (yields dm[j]/dt):
       T_seg_j = T_avg(x_j, t)
       P_seg_j = P_avg(x_j, t)
       ρ_avg = ρ(P_seg_j, T_seg_j)
       f_avg = f(m[j], P_seg_j, T_seg_j)
       
       dm[j]/dt = (A/dx) · [ (P[j] - P[j+1]) - Friction_term - Gravity_term ]
       where Friction and Gravity terms depend on ρ_avg and f_avg.

    STATE VECTOR ORGANIZATION:
    y = [P[0], P[1], ..., P[N-1],   m[0], m[1], ..., m[N-2]]
        <---- N pressures ---->    <-- N-1 mass flows -->
    """

    # Extract parameters
    N = pipeline_config.n_nodes
    nM = N - 1  # Number of mass flow segments
    A = pipeline_config.area
    D = pipeline_config.diameter
    dx = pipeline_config.dx
    dz = pipeline_config.dz
    L = pipeline_config.length

    # Boundary condition functions
    m_in_func = boundary_conditions.inlet_flow_func
    m_out_func = boundary_conditions.outlet_flow_func
    T_in_func = boundary_conditions.Tinlet_func
    T_out_func = boundary_conditions.Toutlet_func

    # Pre-calculate segment inertance (or its inverse)
    inv_L_seg = A / dx
    
    # Pre-calculate node positions
    x_nodes = np.linspace(0, L, N)

    # Track time for periodic logging
    last_log_time = {'t': -1e10}
    log_interval = 7200.0 # Log every 2 hours of simulation time

    # Cache previous step values for dp_dt feature extraction
    prev_state = {'t': None, 'p_avg_barg': None, 'dp_dt_barg_per_h': 0.0}
    
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        """
        RIGHT-HAND SIDE FUNCTION for the ODE system.
        
        This is the core function that the ODE solver calls repeatedly.
        
        WHAT THIS FUNCTION DOES:
        ------------------------
        Given the current time 't' and current state 'y', it computes how
        fast each state variable is changing (dy/dt).
        
        The ODE solver uses this to step the solution forward in time:
            y(t + Δt) ≈ y(t) + dy/dt * Δt
        
        INPUT:
        ------
        t: Current simulation time [seconds]
        y: Current state vector [2N-1 values]
           y = [P[0], P[1], ..., P[N-1], m[0], m[1], ..., m[N-2]]
        
        OUTPUT:
        -------
        dy/dt: Time derivatives of state vector [2N-1 values]
               dy/dt = [dP[0]/dt, dP[1]/dt, ..., dP[N-1]/dt, 
                        dm[0]/dt, dm[1]/dt, ..., dm[N-2]/dt]
        
        COMPUTATION STRATEGY:
        ---------------------
        1. Unpack the state vector into pressures and mass flows
        4. Calculate dP/dt from mass conservation (N equations)
        5. Calculate dm/dt from momentum conservation (N-1 equations)
        6. Pack results back into a single derivative vector
        
        SUPPORT FOR ADAPTIVE KC:
        If kc_model is provided, we re-evaluate the multiplier at each step.
        """
        
        # ═════════════════════════════════════════════════════════════════════
        # STEP 1: UNPACK THE STATE VECTOR
        # ═════════════════════════════════════════════════════════════════════
        # The ODE solver gives us a single vector 'y' containing all state variables.
        # We need to split it into pressures and mass flows for easier manipulation.
        #
        # Structure of state vector y (length = 2N-1):
        #   - First N elements: pressures at nodes P[0] through P[N-1]
        #   - Last N-1 elements: mass flows in segments m[0] through m[N-2]
        #
        # WHY THIS ORDERING?
        # - Convention: put all variables of one type together
        # - Makes it easy to extract: p = y[:N], m = y[N:]
        # - When we return derivatives, we use the same ordering
        
        p = y[:N]    # Extract pressures at N nodes [Pa]
        m = y[N:]    # Extract mass flows in N-1 segments [kg/s]

        # ═════════════════════════════════════════════════════════════════════
        # STEP 2: COMPUTE CURRENT TEMPERATURE PROFILE T(x, t)
        # ═════════════════════════════════════════════════════════════════════
        # Temperature affects gas properties (density, viscosity), so we need
        # to know T at each location and the current time.
        #
        # ASSUMPTION: Data-driven non-linear temperature profile
        # We use a learned PCHIP interpolator to model temperature distribution:
        #   T(x, t) = T_inlet(t) + f(x/L) * [T_outlet(t) - T_inlet(t)]
        #
        # WHY LEARNED SHAPE?
        # - Captures real physics: non-uniform heat transfer, boundary layers, soil effects
        # - More accurate than linear assumption for buried pipelines
        # - Still avoids solving energy equation (much more complex)
        # - Allows time-varying inlet/outlet temperatures (e.g., diurnal cycles)
        #
        # STEP 2.1: Get boundary temperatures at current time
        # The boundary condition functions return temperature [K] at time t
        T_in_t = T_in_func(t)    # Inlet temperature [K] at current time
        T_out_t = T_out_func(t)  # Outlet temperature [K] at current time
        
        # STEP 2.2: Apply learned temperature profile shape
        # Using data-driven PCHIP model that captures non-linear temperature distribution
        # The model interpolates between T_inlet and T_outlet using learned shape from data
        #
        # This is vectorized: all N temperatures computed at once
        T_nodes = temperature_profile(x_nodes, 0, L, T_in_t, T_out_t)
        # Result: T_nodes[0] = T_in_t (inlet), T_nodes[N-1] = T_out_t (outlet)

        # ═════════════════════════════════════════════════════════════════════
        # STEP 3: GET CURRENT BOUNDARY CONDITIONS FOR FLOW
        # ═════════════════════════════════════════════════════════════════════
        # The mass flow rates at the pipeline ends may change with time
        # (e.g., scheduled ramp-ups, shutdowns, valve operations).
        #
        # These boundary conditions tell us:
        # - How much gas is being injected at the inlet (from compressor/source)
        # - How much gas is being withdrawn at the outlet (to customers/storage)
        #
        # The boundary condition functions were created earlier and handle
        # schedules, smooth transitions, etc.
        
        m_in = m_in_func(t)    # Inlet mass flow [kg/s] at current time
        m_out = m_out_func(t)  # Outlet mass flow [kg/s] at current time

        # ═════════════════════════════════════════════════════════════════════
        # PRE-STEP: Evaluate Adaptive k_c if model provided (calibration-consistent)
        # ═════════════════════════════════════════════════════════════════════
        kc_dynamic = kc_multiplier
        if kc_model and 'coefficients' in kc_model and 'normalization' in kc_model:
            try:
                # Feature units must match calibration: barg, °C, kg/s, barg/h
                p_avg_barg = float(np.mean(p) - 101325.0) / 1e5
                t_avg_degC = float(np.mean(T_nodes) - 273.15)
                net_flow_kg_s = float(m_in - m_out)

                # dP/dt in barg/h computed directly from simulated state
                dp_dt_barg_per_h = float(prev_state.get('dp_dt_barg_per_h', 0.0) or 0.0)
                t_prev = prev_state.get('t')
                p_prev = prev_state.get('p_avg_barg')
                if t_prev is not None and p_prev is not None:
                    dt_s = float(t - t_prev)
                    if dt_s > 0.0:
                        dp_dt_barg_per_h = (p_avg_barg - float(p_prev)) / (dt_s / 3600.0)

                prev_state['t'] = float(t)
                prev_state['p_avg_barg'] = float(p_avg_barg)
                prev_state['dp_dt_barg_per_h'] = float(dp_dt_barg_per_h)

                norm = kc_model['normalization']
                coeffs = kc_model['coefficients']
                k_val = float(kc_model.get('k0_base', 1.0))

                for fname, beta in coeffs.items():
                    if fname == 'pressure':
                        f_val = p_avg_barg
                    elif fname == 'temperature':
                        f_val = t_avg_degC
                    elif fname == 'net_flow':
                        f_val = net_flow_kg_s
                    elif fname == 'flow_in':
                        f_val = float(m_in)
                    elif fname == 'flow_out':
                        f_val = float(m_out)
                    elif fname == 'dp_dt':
                        f_val = dp_dt_barg_per_h
                    else:
                        f_val = 0.0

                    f_mean = float(norm.get(f"{fname}_mean", 0.0))
                    f_std = float(norm.get(f"{fname}_std", 1.0))
                    f_norm = (f_val - f_mean) / f_std if f_std > 0.0 else 0.0
                    k_val += float(beta) * float(f_norm)

                if np.isfinite(k_val):
                    kc_dynamic = max(0.01, float(k_val))

                if t - last_log_time['t'] >= log_interval:
                    feat_str = ", ".join([f"{k}={v:.3f}" for k, v in {
                        'P_barg': p_avg_barg,
                        'T_C': t_avg_degC,
                        'net_kg_s': net_flow_kg_s,
                        'dpdt_barg_h': dp_dt_barg_per_h,
                    }.items()])
                    print(f"  [SIM] t={t/3600:.1f}h | kc_eff={kc_dynamic:.6f} | {feat_str}")
                    last_log_time['t'] = t

            except Exception:
                kc_dynamic = kc_multiplier

        # ═════════════════════════════════════════════════════════════════════
        # PART 1: COMPUTE dP/dt FROM MASS CONSERVATION
        # ═════════════════════════════════════════════════════════════════════
        # Mass conservation tells us how pressure changes due to flow imbalances.
        #
        # EQUATION: dP/dt = (ṁ_in - ṁ_out) / C
        # where C = capacitance = (dρ/dP) * V
        #
        # PHYSICAL MEANING:
        # - If more gas flows in than out → gas accumulates → pressure rises
        # - If more gas flows out than in → gas depletes → pressure drops
        # - The capacitance C determines how sensitive pressure is to flow changes
        #
        # IMPLEMENTATION STRATEGY:
        # We use a JIT-compiled function for speed, but we need to prepare
        # inputs first (vectorized operations are fast in NumPy).
        
        # STEP 1.1: Pre-compute capacitance at all nodes
        # -----------------------------------------------
        # Capacitance depends on local pressure and temperature:
        #   C[i] = (dρ/dP)[P[i], T[i]] * V_node
        #
        # We compute all N capacitance values at once (vectorized).
        # We pass kc_dynamic (calculated above) as an override.
        capacitance_values = capacitance_func(p, T_nodes, kc_override=kc_dynamic)
        # Result: array of length N, one capacitance per node [kg/Pa]
        
        # STEP 1.2: Call JIT-compiled mass conservation kernel
        # -----------------------------------------------------
        # This function implements the discretized mass conservation equation
        # for all N nodes. It's JIT-compiled with Numba for 5-10x speedup.
        #
        # Inputs:
        #   - p: current pressures at all nodes
        #   - m: current mass flows in all segments
        #   - m_in, m_out: boundary mass flows
        #   - T_nodes: temperatures at all nodes (affects properties)
        #   - capacitance_values: pre-computed capacitances
        #
        # Output:
        #   - dpdt: pressure time derivatives at all N nodes [Pa/s]
        dpdt = compute_mass_conservation_derivatives(
            p, m, m_in, m_out, T_nodes, capacitance_values
        )

        # ═════════════════════════════════════════════════════════════════════
        # PART 2: COMPUTE dm/dt FROM MOMENTUM CONSERVATION
        # ═════════════════════════════════════════════════════════════════════
        # Momentum conservation tells us how mass flow changes due to forces.
        #
        # EQUATION: dm/dt = (A/dx) * [ΔP - ΔP_friction - ΔP_gravity]
        #
        # THREE FORCES:
        # 1. Pressure gradient: pushes gas from high to low pressure
        # 2. Friction: opposes flow, dissipates energy
        # 3. Gravity: opposes flow uphill, assists flow downhill
        #
        # IMPLEMENTATION STRATEGY:
        # Gas properties (density, viscosity) are needed for friction calculation.
        # These properties vary with P and T, so we need to evaluate them at
        # each segment's average conditions.
        
        # STEP 2.1: Compute average conditions at segment centers
        # --------------------------------------------------------
        # Mass flows are defined at segment centers (staggered grid).
        # We need P and T at these centers for property evaluation.
        #
        # Segment j is between nodes j and j+1.
        # We approximate segment conditions as the average of the two nodes.
        #
        # For all N-1 segments, compute:
        #   T_avg[j] = (T[j] + T[j+1]) / 2
        #   P_avg[j] = (P[j] + P[j+1]) / 2
        #
        # This is vectorized using NumPy slicing:
        #   T_nodes[:-1] = [T[0], T[1], ..., T[N-2]]  (all nodes except last)
        #   T_nodes[1:]  = [T[1], T[2], ..., T[N-1]]  (all nodes except first)
        T_avg_segments = 0.5 * (T_nodes[:-1] + T_nodes[1:])  # N-1 values
        p_avg_segments = 0.5 * (p[:-1] + p[1:])              # N-1 values
        
        # STEP 2.2: Evaluate gas properties at segment centers
        # -----------------------------------------------------
        # We need density and friction factor at each segment.
        # Both depend on local pressure, temperature, and mass flow.
        #
        # DENSITY: ρ(P, T)
        # - Higher pressure → higher density (compression)
        # - Higher temperature → lower density (thermal expansion)
        # - Computed from equation of state (via lookup table or CoolProp)
        rho_values = rho_func(p_avg_segments, T_avg_segments)  # N-1 values [kg/m³]
        
        # FRICTION FACTOR: f(m, P, T)
        # - Depends on Reynolds number Re = ρvD/μ
        # - Reynolds number depends on m (via v = m/(ρA)), P, T (via ρ, μ)
        # - Calculated using Haaland approximation
        f_values = friction_func(m, p_avg_segments, T_avg_segments)  # N-1 values [-]
        
        # STEP 2.3: Prepare elevation data
        # ---------------------------------
        # Elevation change can be:
        # - A single scalar (uniform slope) → convert to array
        # - An array (variable elevation from CSV) → use directly
        #
        # We need an array of length N-1 (one elevation change per segment)
        if hasattr(dz, '__len__') and len(dz) == nM:
            # Already an array of the right length
            dz_array = dz
        else:
            # Scalar or wrong length: create uniform array
            dz_array = np.full(nM, dz)
        
        # STEP 2.4: Call JIT-compiled momentum conservation kernel
        # ---------------------------------------------------------
        # This function implements the discretized momentum equation
        # for all N-1 segments. It's JIT-compiled with Numba for speed.
        #
        # Inputs:
        #   - p: current pressures at all nodes (needed for pressure gradient)
        #   - m: current mass flows in all segments
        #   - T_nodes: temperatures at all nodes (for reference, may not be used)
        #   - rho_values: pre-computed densities at segments
        #   - f_values: pre-computed friction factors at segments
        #   - dz_array: elevation changes for segments
        #   - A, D, dx, g: geometry and physical constants
        #
        # Output:
        #   - dmdt: mass flow time derivatives at all N-1 segments [kg/s²]
        dmdt = compute_momentum_derivatives(
            p, m, T_nodes, rho_values, f_values, dz_array, A, D, dx, g
        )

        # ═════════════════════════════════════════════════════════════════════
        # STEP 4: PACK DERIVATIVES BACK INTO SINGLE VECTOR
        # ═════════════════════════════════════════════════════════════════════
        # The ODE solver expects a single vector dy/dt with the same structure
        # as the state vector y.
        #
        # We computed:
        #   - dpdt: N pressure derivatives
        #   - dmdt: N-1 mass flow derivatives
        #
        # Concatenate them in the same order as the state vector:
        #   dy/dt = [dP[0]/dt, ..., dP[N-1]/dt, dm[0]/dt, ..., dm[N-2]/dt]
        #
        # The ODE solver will use this to update the state:
        #   y_new = y_old + dy/dt * Δt (simplified; actual method is more sophisticated)
        return np.concatenate([dpdt, dmdt])

    return rhs


def run_transient_simulation(
    rhs_func: Callable,
    y0: np.ndarray,
    t_end: float,
    sim_config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None
) -> dict:
    """
    Run the transient simulation using adaptive ODE solver.
    """

    print("")
    print(f" TRANSIENT SIMULATION ".center(80, '━'))
    print("  Integrating ODEs...")
    start_time = time.time()

    # Progress tracking wrapper
    last_p = [0.0]
    def tracked_rhs(t, y):
        if progress_callback and t_end > 0:
            p = (t / t_end) * 100
            # Only update every 1% to avoid overhead
            if p - last_p[0] >= 1.0:
                progress_callback(p)
                last_p[0] = p
        return rhs_func(t, y)

    # Solve ODE system
    sol = solve_ivp(
        tracked_rhs,                 # Wrapped function
        [0, t_end],                  # Time span [t0, tf]
        y0,                          # Initial conditions
        method='RK45',               # Runge-Kutta 4/5 adaptive method
        rtol=sim_config.rtol,        # Relative tolerance
        atol=sim_config.atol,        # Absolute tolerance
        max_step=sim_config.max_step # Maximum time step [s]
    )

    end_time = time.time()

    # Final 100% update
    if progress_callback:
        progress_callback(100.0)

    # Check if integration was successful
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    return {
        'solution': sol,
        'execution_time': end_time - start_time,
        'n_steps': len(sol.t)
    }


# ==================================================================================
# SECTION 7: POST-PROCESSING MODULE
# ==================================================================================
# After simulation, we compute derived quantities and verify conservation laws.

def compute_line_pack(
    p_solution: np.ndarray,
    times: np.ndarray,
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    rho_func: Callable,
    boundary_conditions: BoundaryConditions,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None
) -> np.ndarray:
    """
    Compute total gas inventory (line pack) in pipeline over time.

    LINE PACK DEFINITION (NON-ISOTHERMAL):
    -------------------------------------
    Line pack is the total mass of gas stored in the pipeline:
        M_total = ∫ ρ dV = Σ (ρ_i · V_node_i)

    In our discretization, each node 'i' represents a control volume
    of V_node = A * dx.
    
    The density `ρ_i` must be computed at the pressure `P_i` and
    temperature `T_i` *at time t*.

        M_total(t) = Σ (ρ(P_i(t), T_i(t)) · A · dx)

    Args:
        p_solution: Pressure at all nodes over time [N×T array]
        times: Time points [T array]
        pipeline_config: Pipeline geometry
        fluid_config: Fluid properties
        rho_func: Density function rho(P, T)
        boundary_conditions: BC object with Tinlet_func and Toutlet_func
        kc_multiplier: Capacitance multiplier to apply to line pack [float]

    Returns:
        pack: Total line pack at each time [T array] [kg]
    """

    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    L = pipeline_config.length

    n_times = len(times)

    # Pre-calculate node volume and positions
    V_node = A * dx
    x_nodes = np.linspace(0, L, N)

    # DEBUG: Verify geometry
    total_volume = V_node * N
    print(f"  [LINEPACK_DEBUG] Pipeline: L={L:.0f}m, D={pipeline_config.diameter:.3f}m, N={N}")
    print(f"  [LINEPACK_DEBUG] Node volume: V_node={V_node:.1f} m³, Total vol={total_volume:.1f} m³")
    
    # Get T boundary functions
    T_in_func = boundary_conditions.Tinlet_func
    T_out_func = boundary_conditions.Toutlet_func

    # Pre-compute density grid [N × T] for all nodes and all times
    # This allows vectorized computation and parallel JIT execution
    rho_grid = np.zeros((N, n_times))
    
    for j in range(n_times):
        t_j = times[j]
        
        # Get temperature profile at this time
        T_in_j = T_in_func(t_j)
        T_out_j = T_out_func(t_j)
        T_nodes_j = temperature_profile(x_nodes, 0, L, T_in_j, T_out_j)
        
        # Compute density at each node for this time
        for i in range(N):
            rho_grid[i, j] = rho_func(p_solution[i, j], T_nodes_j[i])
    
    # DEBUG: Check density after computation
    print(f"  [LINEPACK_DEBUG] Initial density range: [{np.min(rho_grid[:,0]):.2f}, {np.max(rho_grid[:,0]):.2f}] kg/m³")

    # Use JIT-compiled parallel kernel for line pack computation
    pack = compute_line_pack_kernel(p_solution, rho_grid, V_node)

    # DEBUG: Unscaled pack
    print(f"  [LINEPACK_DEBUG] Unscaled pack: initial={pack[0]/1000:.1f}t, final={pack[-1]/1000:.1f}t, change={(pack[-1]-pack[0])/1000:.1f}t")

    # Apply capacitance multiplier to inventory to remain consistent with GEO methodology.
    # Scalar k_c: pack_scaled(t) = k_c * pack(t)
    # Adaptive k_c model: pack_scaled(t) = k_c(t) * pack(t)
    if kc_model and isinstance(kc_model, dict) and kc_model.get('coefficients') and kc_model.get('normalization'):
        try:
            norm = kc_model['normalization']
            coeffs = kc_model['coefficients']
            k0 = float(kc_model.get('k0_base', 1.0))

            # Boundary flows for features (drift-corrected if drift was enabled upstream)
            m_in_series = np.array([float(boundary_conditions.inlet_flow_func(t)) for t in times], dtype=float)
            m_out_series = np.array([float(boundary_conditions.outlet_flow_func(t)) for t in times], dtype=float)
            net_flow_series = m_in_series - m_out_series

            # Pressure and temperature features (use system-wide averages)
            p_avg_barg_series = (np.mean(p_solution, axis=0) - 101325.0) / 1e5

            # Temperature profile average at each time (consistent with solver temperature model)
            t_avg_degC_series = np.empty_like(times, dtype=float)
            for j, t_j in enumerate(times):
                T_in_j = float(T_in_func(t_j))
                T_out_j = float(T_out_func(t_j))
                T_nodes_j = temperature_profile(x_nodes, 0, L, T_in_j, T_out_j)
                t_avg_degC_series[j] = float(np.mean(T_nodes_j) - 273.15)

            # dp/dt feature in barg/h from simulated pressure state
            try:
                dp_dt_barg_per_h_series = np.abs(np.gradient(p_avg_barg_series, times / 3600.0))
            except Exception:
                dp_dt_barg_per_h_series = np.zeros_like(times, dtype=float)

            kc_series = np.full_like(times, k0, dtype=float)
            for fname, beta in coeffs.items():
                beta_f = float(beta)
                if fname == 'pressure':
                    f_series = p_avg_barg_series
                elif fname == 'temperature':
                    f_series = t_avg_degC_series
                elif fname == 'net_flow':
                    f_series = net_flow_series
                elif fname == 'flow_in':
                    f_series = m_in_series
                elif fname == 'flow_out':
                    f_series = m_out_series
                elif fname == 'dp_dt':
                    f_series = dp_dt_barg_per_h_series
                else:
                    f_series = np.zeros_like(times, dtype=float)

                f_mean = float(norm.get(f"{fname}_mean", 0.0))
                f_std = float(norm.get(f"{fname}_std", 1.0))
                if f_std > 0.0:
                    f_norm = (f_series - f_mean) / f_std
                else:
                    f_norm = np.zeros_like(times, dtype=float)
                kc_series += beta_f * f_norm

            kc_series = np.where(np.isfinite(kc_series), kc_series, float(kc_multiplier))
            kc_series = np.maximum(kc_series, 0.01)

            # DEBUG: Compare k_c series with expected range
            print(f"  [LINEPACK_KC_DEBUG] k0={k0:.4f}, kc_series range: [{np.min(kc_series):.4f}, {np.max(kc_series):.4f}], mean={np.mean(kc_series):.4f}")
            print(f"  [LINEPACK_KC_DEBUG] pack unscaled: [{np.min(pack):.1f}, {np.max(pack):.1f}] kg")
            print(f"  [LINEPACK_KC_DEBUG] pack scaled: [{np.min(pack*kc_series):.1f}, {np.max(pack*kc_series):.1f}] kg")

            return pack * kc_series
        except Exception as e:
            print(f"  [LINEPACK_KC_DEBUG] Exception in adaptive kc: {e}, using scalar {kc_multiplier}")
            return pack * float(kc_multiplier)

    return pack * float(kc_multiplier)


def compute_mass_conservation_error(
    pack: np.ndarray,
    times: np.ndarray,
    boundary_conditions: BoundaryConditions
) -> dict:
    """
    Verify mass conservation by comparing rate of change of line pack
    with net boundary flow.

    Always returns keys expected by GUI & plotting code, including:
      'pack_rate', 'net_flow', 'error', 'relative_error',
      'mean_abs_error', 'max_abs_error', 'rms_error',
      'mean_rel_error', 'max_rel_error', 'norm_mean_abs_error'
    """
    pack = np.asarray(pack)
    times = np.asarray(times)

    # 1. Compute d(LinePack)/dt (shape: len(times))
    # np.gradient handles non-uniform time spacing
    try:
        pack_rate = np.gradient(pack, times)
    except Exception:
        # Fallback: finite diff (safe)
        dt = np.diff(times)
        dp = np.diff(pack)
        rate = np.empty_like(pack)
        rate[0] = dp[0] / (dt[0] if dt[0] != 0 else 1.0)
        rate[-1] = dp[-1] / (dt[-1] if dt[-1] != 0 else 1.0)
        if len(times) > 2:
            rate[1:-1] = (pack[2:] - pack[:-2]) / (times[2:] - times[:-2])
        pack_rate = rate

    # 2. Compute net flow (ṁ_in - ṁ_out) at each time point
    try:
        net_flow = np.array([
            float(boundary_conditions.inlet_flow_func(t) - boundary_conditions.outlet_flow_func(t))
            for t in times
        ])
    except Exception:
        # If BC functions fail, fallback to zeros and warn
        print("Warning: failed to evaluate boundary flow functions in compute_mass_conservation_error; using zeros.")
        net_flow = np.zeros_like(times, dtype=float)

    # 3. Compute error (absolute)
    error = pack_rate - net_flow

    # DEBUG: Log pack_rate vs net_flow for diagnosis
    if len(times) > 0:
        print(f"  [MASS_CONS_DEBUG] t=0: pack_rate={pack_rate[0]:.3f}, net_flow={net_flow[0]:.3f}, error={error[0]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=mid: pack_rate={pack_rate[len(times)//2]:.3f}, net_flow={net_flow[len(times)//2]:.3f}")
        print(f"  [MASS_CONS_DEBUG] t=end: pack_rate={pack_rate[-1]:.3f}, net_flow={net_flow[-1]:.3f}")
        print(f"  [MASS_CONS_DEBUG] pack total range: [{np.min(pack):.1f}, {np.max(pack):.1f}] kg")
        print(f"  [MASS_CONS_DEBUG] net_flow mean: {np.mean(net_flow):.3f} kg/s, integrated: {np.trapz(net_flow, times)/1000:.1f} tonnes")

    # 4. Relative error (%) per time step (safe divide)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_error = np.abs(error) / (np.abs(net_flow) + 1e-12) * 100.0

    # Clean up numeric issues: make sure arrays are finite and same length as times
    def safe_array(a, fallback):
        a = np.asarray(a)
        if a.shape != times.shape:
            return np.full_like(times, fallback, dtype=float)
        a = np.where(np.isfinite(a), a, fallback).astype(float)
        return a

    pack_rate = safe_array(pack_rate, 0.0)
    net_flow = safe_array(net_flow, 0.0)
    error = safe_array(error, 0.0)
    relative_error = safe_array(relative_error, 0.0)

    # Statistics (use finite values)
    finite_err = error[np.isfinite(error)]
    finite_rel = relative_error[np.isfinite(relative_error)]

    mean_abs_error = float(np.mean(np.abs(finite_err))) if finite_err.size else 0.0
    max_abs_error = float(np.max(np.abs(finite_err))) if finite_err.size else 0.0
    rms_error = float(np.sqrt(np.mean(finite_err**2))) if finite_err.size else 0.0

    mean_rel_error = float(np.mean(finite_rel)) if finite_rel.size else 0.0
    max_rel_error = float(np.max(finite_rel)) if finite_rel.size else 0.0

    # Normalized mean absolute error (as % of mean abs boundary flow) when sensible
    mean_abs_flow = np.mean(np.abs(net_flow))
    if mean_abs_flow < 1e-6:
        norm_mean_abs_error = mean_abs_error  # absolute error fallback
    else:
        norm_mean_abs_error = float(mean_abs_error / mean_abs_flow * 100.0)

    return {
        'pack_rate': pack_rate,                 # dM/dt [kg/s]
        'net_flow': net_flow,                   # ṁ_in - ṁ_out [kg/s]
        'error': error,                         # Absolute error [kg/s]
        'relative_error': relative_error,       # Relative error (%) per time step
        'mean_abs_error': mean_abs_error,       # mean absolute error [kg/s]
        'max_abs_error': max_abs_error,         # max absolute error [kg/s]
        'rms_error': rms_error,                 # RMS error [kg/s]
        'mean_rel_error': mean_rel_error,       # mean relative error (%)
        'max_rel_error': max_rel_error,         # max relative error (%)
        'norm_mean_abs_error': norm_mean_abs_error
    }




# ==================================================================================
# SECTION 8: MAIN EXECUTION FUNCTION
# ==================================================================================

def run_pipeline_simulation(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    operating_cond: OperatingConditions,
    sim_config: SimulationConfig,
    data_files_config: DataFilesConfig,  # NEW PARAMETER
    inlet_schedule_override: Optional[dict] = None,
    outlet_schedule_override: Optional[dict] = None,
    inlet_temp_schedule_override: Optional[dict] = None,
    outlet_temp_schedule_override: Optional[dict] = None,
    boundary_conditions_override: Optional[BoundaryConditions] = None,
    kc_multiplier: float = 1.0,
    kc_model: Optional[dict] = None,
    drift_info: Optional[dict] = None,
    verbose: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None
) -> dict:
    """Main orchestration function for complete pipeline simulation."""

    # =========================================================================
    # STEP 0: Load external data files
    # =========================================================================
    if verbose:
        print("")
        print(f" LOADING EXTERNAL DATA FILES ".center(80, '━'))
    
    # Load elevation profile
    dz_array = load_elevation_profile(data_files_config, pipeline_config)
    pipeline_config.dz_array = dz_array  # Update config
    
    # Load gas properties from NPZ
    rho_func, drho_dp_func, viscosity_func = create_property_functions_from_npz(
        data_files_config,
        fluid_config
    )
    
    # Set viscosity function in fluid_config
    fluid_config.viscosity_func = viscosity_func
    
    # =========================================================================
    # STEP 2: Build friction factor function
    # =========================================================================
    friction_func = create_friction_factor_function(
        pipeline_config, fluid_config, rho_func, sim_config.use_lru_cache
    )

    # =========================================================================
    # STEP 3: Solve steady-state
    # =========================================================================
    if verbose:
        print("")
        print(f" SOLVING STEADY STATE ".center(80, '━'))

    p_steady = solve_steady_state(
        pipeline_config, fluid_config, operating_cond,
        rho_func, friction_func
    )

    if verbose:
        print(f"  Steady state solved:")
        print(f"  p_in={p_steady[0]/1e5:.2f} bar, p_out={p_steady[-1]/1e5:.2f} bar")
        print(f"  T_in={operating_cond.T_inlet:.2f} K, T_out={operating_cond.T_outlet:.2f} K")
        # Note: operating_cond.mass_flow is updated in-place
        print(f"  mass_flow={operating_cond.mass_flow:.4f} kg/s")

    # =========================================================================
    # STEP 4: Create transient boundary conditions
    # =========================================================================
    if verbose:
        print("")
        print(f" CREATING BOUNDARY CONDITIONS ".center(80, '━'))

    # Use default schedules if overrides are not provided
    
    if boundary_conditions_override is not None:
            print("  > Using provided BoundaryConditions override (e.g., Absolute Schedule).")
            boundary_conditions = boundary_conditions_override
            
            if drift_info and drift_info.get('enabled'):
                print(f"  > Drift Correction Active: {drift_info['value']:.4f} kg/s")
                print(f"  > Allocation Policy: {drift_info['policy'].capitalize()}")
    else:
        # This is all the previous logic, now in an 'else' block
        print("  > Using multiplier-based schedules.")
        # Default FLOW schedules
        inlet_schedule = inlet_schedule_override if inlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 2.0, 6.0]),
            'multipliers': np.array([1.0, 0.7, 1.0]),
            'transition_time': 600.0 # 10 minutes
        }
        outlet_schedule = outlet_schedule_override if outlet_schedule_override is not None else {
            'times_hr': np.array([0.0, 6.0]),
            'multipliers': np.array([1.0, 1.2]),
            'transition_time': 1800.0 # 30 minutes
        }

        # Default TEMPERATURE schedules (constant at steady-state)
        inlet_temp_schedule = inlet_temp_schedule_override # Default is None (constant)
        outlet_temp_schedule = outlet_temp_schedule_override # Default is None (constant)

        if any(s is not None for s in [inlet_schedule_override, outlet_schedule_override,
                                      inlet_temp_schedule_override, outlet_temp_schedule_override]):
             print("  > Using provided multiplier/value schedules.")
        else:
             print("  > Using default internal schedules (flow changes, temp constant).")

        boundary_conditions = create_boundary_conditions_from_schedule(
            base_mass_flow=operating_cond.mass_flow,
            T_inlet_base=operating_cond.T_inlet,
            T_outlet_base= operating_cond.T_outlet,
            inlet_schedule=inlet_schedule,
            outlet_schedule=outlet_schedule,
            inlet_temp_schedule=inlet_temp_schedule,
            outlet_temp_schedule=outlet_temp_schedule
        )

    # Apply drift as a true boundary mass imbalance inside the engine so it cannot be bypassed.
    if drift_info and drift_info.get('enabled'):
        eps = float(drift_info.get('value', 0.0) or 0.0)
        policy = str(drift_info.get('policy', 'split'))
        inlet_raw = boundary_conditions.inlet_flow_func
        outlet_raw = boundary_conditions.outlet_flow_func

        # DEBUG: Verify raw boundary flows before drift
        print(f"  [DRIFT_DEBUG] BEFORE: inlet(0)={inlet_raw(0.0):.3f}, outlet(0)={outlet_raw(0.0):.3f}, net={inlet_raw(0.0)-outlet_raw(0.0):.3f}")
        if policy == 'inlet':
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - e)
            outlet_corr = outlet_raw
        elif policy == 'outlet':
            inlet_corr = inlet_raw
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + e)
        else:
            inlet_corr = (lambda t, f=inlet_raw, e=eps: float(f(t)) - 0.5 * e)
            outlet_corr = (lambda t, f=outlet_raw, e=eps: float(f(t)) + 0.5 * e)

        boundary_conditions = BoundaryConditions(
            inlet_flow_func=inlet_corr,
            outlet_flow_func=outlet_corr,
            Tinlet_func=boundary_conditions.Tinlet_func,
            Toutlet_func=boundary_conditions.Toutlet_func,
        )

        # DEBUG: Verify corrected boundary flows after drift
        print(f"  [DRIFT_DEBUG] AFTER:  inlet(0)={inlet_corr(0.0):.3f}, outlet(0)={outlet_corr(0.0):.3f}, net={inlet_corr(0.0)-outlet_corr(0.0):.3f}, eps={eps:.3f}")

    # =========================================================================
    # STEP 5: Setup initial conditions for ODE system
    # =========================================================================
    N = pipeline_config.n_nodes
    nM = N - 1

    # Initial pressure: steady-state profile
    p0 = p_steady.copy()

    # Initial mass flow: uniform steady-state flow
    try:
        m_in0 = float(boundary_conditions.inlet_flow_func(0.0))
        m_out0 = float(boundary_conditions.outlet_flow_func(0.0))
        m0_val = 0.5 * (m_in0 + m_out0)
        print(f"  [DRIFT_DEBUG] Initial m0: m_in0={m_in0:.3f}, m_out0={m_out0:.3f}, m0_val={m0_val:.3f}")
        if not np.isfinite(m0_val):
            raise ValueError("non-finite boundary flows")
        m0 = np.ones(nM) * float(m0_val)
    except Exception as e:
        print(f"  [DRIFT_DEBUG] Exception in m0 init: {e}, using operating.mass_flow={operating_cond.mass_flow:.3f}")
        m0 = np.ones(nM) * operating_cond.mass_flow

    # Concatenate into state vector y0 = [P_nodes, m_segments]
    y0 = np.concatenate([p0, m0])

    # =========================================================================
    # STEP 6: Create ODE system functions
    # =========================================================================
    capacitance_func = create_capacitance_function(pipeline_config, drho_dp_func, kc_multiplier, kc_model)
    
    if verbose:
        if kc_model:
            print(f"  > Applying Adaptive k_c model (Features: {list(kc_model.get('coefficients', {}).keys())})")
            print(f"  > Initial/Base k_c: {kc_model.get('k0_base', 1.0):.4f}")
        elif kc_multiplier != 1.0:
            print(f"  > Applying scalar k_c multiplier: {kc_multiplier:.4f}")

    # DEBUG: Verify boundary conditions passed to RHS
    print(f"  [DRIFT_DEBUG] RHS setup: inlet(0)={boundary_conditions.inlet_flow_func(0.0):.3f}, outlet(0)={boundary_conditions.outlet_flow_func(0.0):.3f}, net={boundary_conditions.inlet_flow_func(0.0)-boundary_conditions.outlet_flow_func(0.0):.3f}")

    rhs_func = create_rhs_function(
        pipeline_config, fluid_config, boundary_conditions,
        rho_func, friction_func, capacitance_func,
        kc_multiplier=kc_multiplier,
        kc_model=kc_model
    )

    # =========================================================================
    # STEP 7: Run transient simulation
    # =========================================================================
    if verbose:
        print("")
        print(f" RUNNING TRANSIENT SIMULATION ".center(80, '━'))
        print(f"  Simulation time: {sim_config.t_end/3600:.1f} hours")

    result = run_transient_simulation(rhs_func, y0, sim_config.t_end, sim_config, progress_callback)

    if verbose:
        print(f"  Simulation complete: {result['n_steps']} steps in {result['execution_time']:.2f} seconds")

    # =========================================================================
    # STEP 8: Post-process results
    # =========================================================================

    # Extract solution
    sol = result['solution']
    p_solution = sol.y[:N, :]
    m_solution = sol.y[N:, :]

    if verbose:
        print("")
        print(f" POST-PROCESSING RESULTS ".center(80, '━'))
        print("  Computing line pack (using variable temperature)...")

    pack = compute_line_pack(
        p_solution, sol.t, pipeline_config,
        fluid_config, rho_func, boundary_conditions,
        kc_multiplier=kc_multiplier,
        kc_model=kc_model
    )

    # Compute conservation error
    conservation = compute_mass_conservation_error(
        pack, sol.t, boundary_conditions
    )

    if verbose:
        print(f"\n  Mass Conservation Analysis:")
        print(f"    Mean abs error: {conservation['mean_abs_error']:.4f} kg/s")
        print(f"    Max abs error:  {conservation['max_abs_error']:.4f} kg/s")
        print(f"    Mean rel error: {conservation['mean_rel_error']:.4f}%")


    # Return all results
    return {
        'times': sol.t,
        'pressures': p_solution,
        'mass_flows': m_solution,
        'line_pack': pack,
        'p_steady': p_steady,
        'execution_time': result['execution_time'],
        'n_steps': result['n_steps'],
        'conservation': conservation,
        'functions': {
            'rho': rho_func,
            'drho_dp': drho_dp_func,
            'friction': friction_func
        },
        'boundaries': boundary_conditions,
        'config': {
            'pipeline': pipeline_config,
            'fluid': fluid_config,
            'operating': operating_cond,
            'simulation': sim_config
        }
    }


# ==================================================================================
# SECTION 9: PLOTTING FUNCTIONS
# ==================================================================================

# (Plotting functions remain largely the same, but we must
#  pass `boundary_conditions` to `plot_boundary_flows` and
#  `generate_all_plots`)

sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": "#1a1a1a",
    "figure.facecolor": "#121212",
    "grid.color": "#333333",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",
    "axes.edgecolor": "#555555",
    "font.family": "monospace"
})

from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.image as mpimg

def _logo_path():
    try:
        base = os.path.dirname(__file__)
    except NameError:
        base = os.getcwd()
    return os.path.join(base, "assets/In-Salah-Gas.png")

def add_logo_watermark(fig, size_coeff=0.4, alpha=0.2):
    path = _logo_path()
    if not os.path.exists(path):
        return

    try:
        img = mpimg.imread(path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)

        # Apply transparency correctly
        img = img.copy()
        if img.shape[-1] == 3:
            # Add alpha channel if missing
            alpha_channel = np.full(img.shape[:2] + (1,), alpha)
            img = np.concatenate((img, alpha_channel), axis=-1)
        else:
            img[..., 3] = img[..., 3] * alpha

        def compute_zoom_for_fig(f):
            w_in, h_in = f.get_size_inches()
            dpi = getattr(f, "dpi", 100) or 100
            desired_inches = size_coeff * min(w_in, h_in)
            desired_pixels = desired_inches * dpi
            img_width_px = img.shape[1] if img.shape[1] > 0 else 1
            return float(desired_pixels) / float(img_width_px)

        if hasattr(fig, "_logo_ab"):
            fig._logo_ab.remove()

        offset_image = OffsetImage(img, zoom=1.0, resample=True, interpolation="bilinear")

        ab = AnnotationBbox(
            offset_image,
            (0.5, 0.5),
            xycoords="figure fraction",
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0
        )
        fig.add_artist(ab)
        fig._logo_ab = ab
        fig._logo_offset_image = offset_image

        def _on_resize(event):
            try:
                new_zoom = compute_zoom_for_fig(fig)
                fig._logo_offset_image.set_zoom(new_zoom)
                if fig.canvas is not None:
                    fig.canvas.draw_idle()
            except Exception:
                pass

        if hasattr(fig, "_logo_resize_cid"):
            fig.canvas.mpl_disconnect(fig._logo_resize_cid)

        cid = fig.canvas.mpl_connect("resize_event", _on_resize)
        fig._logo_resize_cid = cid

        # Set initial zoom
        fig._logo_offset_image.set_zoom(compute_zoom_for_fig(fig))
    except Exception as e:
        print(f"Warning: Could not add logo watermark. {e}")


def plot_pressure_profiles(results: dict, pipeline_config: PipelineConfig,
                          snapshot_times: list = None):
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    times = np.asarray(results['times'])
    psol = results['pressures']
    N = pipeline_config.n_nodes

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325
    L = pipeline_config.length
    
    # Get datetime info for labels
    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        if start_dt:
            dt = start_dt + timedelta(seconds=float(times[idx]))
            label = dt.strftime('%Y-%m-%d %H:%M')
        else:
            label = f'{times[idx]/3600:.1f} hr'
        ax.plot(np.linspace(0, L/1000, N), psol[:, idx]/1e5 - 1.01325,
                label=label, color=color, linewidth=2)
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Pressure Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def _convert_times_to_datetime(times_seconds, start_datetime=None):
    """Convert time array in seconds to datetime array."""
    if start_datetime is None:
        # Fallback: use current time as reference
        start_datetime = datetime.now()
    elif isinstance(start_datetime, str):
        # Parse if string
        start_datetime = datetime.fromisoformat(start_datetime.replace(' ', 'T'))
    
    return np.array([start_datetime + timedelta(seconds=float(t)) for t in times_seconds])

def _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10):
    """Configure axis ticks and labels for datetime data."""
    if times_dt is None or len(times_dt) == 0:
        return

    total_ticks = max(2, min(total_ticks, len(times_dt)))
    times_num = mdates.date2num(times_dt)
    tick_positions = np.linspace(times_num[0], times_num[-1], total_ticks)
    tick_labels = []

    for idx, tick in enumerate(tick_positions):
        dt = mdates.num2date(tick)
        if idx == 0 or idx == len(tick_positions) - 1:
            tick_labels.append(dt.strftime('%Y-%m-%d %H:%M'))
        else:
            tick_labels.append(dt.strftime('%H:%M'))

    if axis == 'x':
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', color='white')
        ax.tick_params(axis='x', colors='white')
    else:
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels, color='white')
        ax.tick_params(axis='y', colors='white')

def _configure_datetime_index_axis(ax, times_dt, axis='y', total_ticks=10):
    """Configure axis ticks when axis is based on index positions (e.g., heatmaps)."""
    if times_dt is None or len(times_dt) == 0:
        return

    total_ticks = max(2, min(total_ticks, len(times_dt)))
    index_positions = np.linspace(0, len(times_dt) - 1, total_ticks)
    tick_labels = []

    for idx, pos in enumerate(index_positions):
        dt = times_dt[int(round(pos))]
        if idx == 0 or idx == len(index_positions) - 1:
            tick_labels.append(dt.strftime('%Y-%m-%d\n%H:%M'))
        else:
            tick_labels.append(dt.strftime('%H:%M'))

    if axis == 'y':
        ax.set_yticks(index_positions)
        ax.set_yticklabels(tick_labels, color='white')
        ax.tick_params(axis='y', colors='white')
    else:
        ax.set_xticks(index_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', color='white')
        ax.tick_params(axis='x', colors='white')

def plot_pressure_time_series(results: dict, pipeline_config: PipelineConfig):
    times = np.asarray(results['times'], dtype=float)
    psol = results['pressures']
    N = pipeline_config.n_nodes

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325

    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
    else:
        x_data = times/3600
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            if start_dt:
                ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                          label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
            else:
                ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                          label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker at intersection point (only one trip event per simulation)
        if trip_events:
            event = trip_events[0]  # Only take the first (and only) trip event
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325  # Outlet pressure in barg
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            # Find intersection point with outlet pressure curve
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            highlight_color = '#ff6f61'
            accent_color = '#ffccbc'
            ax.axvline(x=x_pos, color=highlight_color, linestyle='-', alpha=0.9, linewidth=2.5)
            ax.annotate('TRIP EVENT', xy=(x_pos, intersection_y),
                       xytext=(12, 12), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=highlight_color,
                                 edgecolor=accent_color, linewidth=0.8, alpha=0.88),
                       arrowprops=dict(arrowstyle='-|>', color=highlight_color, linewidth=1.2, relpos=(0.5, 0.5)),
                       fontsize=9, color='#1a1a1a', fontweight='bold')
    
    ax.legend()
    ax.set_title('Transient Pressure Response', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()


def plot_pressure_time_series_interactive(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot with clickable vertical line markers."""
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    
    # Create the base plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color = 'deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color = 'green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color = '#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            return x_pos.strftime('%Y-%m-%d %H:%M:%S')
    else:
        x_data = times/3600
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color = 'deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color = 'green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color = '#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            return f'{x_pos:.2f} hrs'
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Interactive functionality setup
    class InteractiveTimeMarkers:
        def __init__(self, figure, axis, x_data_ref, format_func):
            self.fig = figure
            self.ax = axis
            self.x_data = x_data_ref
            self.format_time = format_func
            self.markers = []  # Store (line, text) tuples
            self.add_mode = False  # Toggle for adding markers
            
            # Connect events
            self.fig.canvas.mpl_connect('button_press_event', self.on_click)
            
            # Try both matplotlib and Qt key event handling
            self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
            
            # For Qt backend, also connect to Qt key events
            try:
                if hasattr(self.fig.canvas, 'keyPressEvent'):
                    # Store original keyPressEvent
                    self.original_key_press = self.fig.canvas.keyPressEvent
                    # Override with our handler
                    self.fig.canvas.keyPressEvent = self.qt_key_press_event
                    print("✓ Qt key event handler installed")
            except Exception as e:
                print(f"✗ Could not install Qt key handler: {e}")
            
            # Add instructions to the plot
            self.update_title()
        
        def update_title(self):
            """Update plot title with instructions."""
            base_title = 'Interactive Pressure Time Series'
            mode_status = "ON" if self.add_mode else "OFF"
            instructions = f'A: Toggle Add Mode ({mode_status}) | Click: Add marker when ON | X: Remove last marker'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Handle mouse clicks."""
            if event.inaxes != self.ax or event.button != 1:  # Only left clicks in plot area
                return
            
            # Simple click-to-add when mode is active
            if self.add_mode:
                self.add_marker(event.xdata)
                print(f"Added marker at {self.format_time(event.xdata) if event.xdata else 'unknown position'}")
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the clicked position."""
            if x_pos is None:
                return
            
            # Create vertical line
            line = self.ax.axvline(x=x_pos, color='orange', linestyle='--', alpha=0.8, 
                                  linewidth=1.5)
            
            # Create time label
            time_str = self.format_time(x_pos)
            text = self.ax.text(x_pos, self.ax.get_ylim()[1] * 0.95, time_str,
                               rotation=90, ha='right', va='top', color='orange',
                               fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
            
            # Store marker
            marker_tuple = (line, text)
            self.markers.append(marker_tuple)
            
            print(f"Added time marker at {time_str}")
            self.fig.canvas.draw()
        
        def remove_last_marker(self):
            """Remove the most recently added marker."""
            if self.markers:
                line, text = self.markers.pop()  # Remove last marker
                line.remove()
                text.remove()
                
                print(f"Removed last time marker")
                self.fig.canvas.draw()
            else:
                print("No markers to remove")
        
        def qt_key_press_event(self, event):
            """Handle Qt key press events (for PyQt6 integration)."""
            try:
                # Get the key from Qt event
                from PyQt6.QtCore import Qt
                
                key_text = None
                if event.key() == Qt.Key.Key_A:
                    key_text = 'a'
                elif event.key() == Qt.Key.Key_X:
                    key_text = 'x'
                
                print(f"Qt Key pressed: {event.key()}, mapped to: '{key_text}'")
                
                if key_text:
                    # Create a fake matplotlib event
                    fake_event = type('Event', (), {'key': key_text})()
                    handled = self.on_key_press(fake_event)
                    if handled:
                        return  # Don't call original handler
                
            except Exception as e:
                print(f"Qt key handler error: {e}")
            
            # Call original Qt key handler if we didn't handle it
            if hasattr(self, 'original_key_press'):
                self.original_key_press(event)
        
        def on_key_press(self, event):
            """Handle key press events (matplotlib format)."""
            print(f"Matplotlib Key pressed: '{event.key}'")  # Debug output
            
            # Handle A key to toggle add mode
            if event.key == 'a' or event.key == 'A':
                self.add_mode = not self.add_mode
                mode_text = "ON" if self.add_mode else "OFF"
                print(f"Add mode toggled: {mode_text}")
                self.update_title()
                return True
            
            # Handle X key to remove last marker  
            elif event.key == 'x' or event.key == 'X':
                self.remove_last_marker()
                return True
            
            # Let matplotlib handle other keys normally
            return False
    
    # Create interactive handler
    interactive_handler = InteractiveTimeMarkers(fig, ax, x_data, format_time_label)
    
    # Add initial instructions and focus setup
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED")
    print("="*60)
    print("Instructions:")
    print("• Press 'A' to toggle Add Mode ON/OFF")
    print("• When Add Mode is ON, click anywhere to add time markers") 
    print("• Press 'X' to remove the last added marker")
    print("• Make sure to click on the plot to give it focus first!")
    print("="*60)
    
    # Force the canvas to be focusable and responsive
    try:
        from PyQt6.QtCore import Qt
        fig.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        print("✓ Qt focus policy set to StrongFocus")
    except Exception as e:
        print(f"✗ Could not set Qt focus policy: {e}")
        try:
            fig.canvas.setFocusPolicy(2)  # Fallback: Qt.StrongFocus = 2
            print("✓ Focus policy set (fallback)")
        except:
            print("✗ All focus policy attempts failed")
    
    # Multiple ways to set focus
    def ensure_focus(event):
        """Ensure the canvas has focus for key events."""
        try:
            if hasattr(fig.canvas, 'setFocus'):
                fig.canvas.setFocus()
                print("✓ Focus set via setFocus()")
            if hasattr(fig.canvas, 'get_tk_widget'):
                fig.canvas.get_tk_widget().focus_set()
                print("✓ Focus set via get_tk_widget()")
        except Exception as e:
            print(f"✗ Focus setting failed: {e}")
        print("Plot clicked - attempting to capture key events")
    
    fig.canvas.mpl_connect('button_press_event', ensure_focus)
    
    ax.legend()
    add_logo_watermark(fig)
    plt.tight_layout()
    
    # Try to set initial focus
    try:
        if hasattr(fig.canvas, 'setFocus'):
            fig.canvas.setFocus()
    except:
        pass


def plot_pressure_time_series_interactive_mouse(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot using MOUSE BUTTONS (more reliable in GUI)."""
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    
    # Create the base plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            return x_pos.strftime('%Y-%m-%d %H:%M:%S')
    else:
        x_data = times/3600
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            return f'{x_pos:.2f} hrs'
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Mouse-based interactive functionality
    class MouseInteractiveTimeMarkers:
        def __init__(self, figure, axis, format_func):
            self.fig = figure
            self.ax = axis
            self.format_time = format_func
            self.markers = []  # Store (line, text) tuples
            
            # Connect mouse events with debugging
            print(f"Connecting mouse events to canvas: {self.fig.canvas}")
            print(f"Canvas type: {type(self.fig.canvas)}")
            
            try:
                connection_id = self.fig.canvas.mpl_connect('button_press_event', self.on_click)
                print(f"✓ Mouse event connected with ID: {connection_id}")
            except Exception as e:
                print(f"✗ Failed to connect mouse events: {e}")
            
            # Test if canvas supports events
            try:
                # Try connecting a simple test function
                def test_event(event):
                    print(f"TEST EVENT: Any mouse event detected: {event}")
                
                test_id = self.fig.canvas.mpl_connect('motion_notify_event', test_event)
                print(f"✓ Test motion event connected with ID: {test_id}")
                
                # Disconnect test after a moment to avoid spam
                self.fig.canvas.mpl_disconnect(test_id)
                print("✓ Test event disconnected")
                
            except Exception as e:
                print(f"✗ Canvas event testing failed: {e}")
            
            # Set title with instructions
            self.update_title()
        
        def update_title(self):
            """Update plot title with mouse instructions."""
            base_title = 'Interactive Pressure Time Series'
            marker_count = len(self.markers)
            instructions = f'Left Click: Add marker | Right Click: Remove last | Markers: {marker_count}'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Handle mouse clicks with extensive debugging."""
            print(f"\n=== MOUSE EVENT DEBUG ===")
            print(f"Event received: {event}")
            print(f"Event button: {event.button}")
            print(f"Event inaxes: {event.inaxes}")
            print(f"Target axis: {self.ax}")
            print(f"Event x,y: {event.x}, {event.y}")
            print(f"Event xdata,ydata: {event.xdata}, {event.ydata}")
            print(f"Event canvas: {event.canvas}")
            
            # More permissive check - don't require exact axis match
            if event.xdata is None or event.ydata is None:
                print("✗ Click outside plot area (xdata/ydata is None)")
                return
            
            print(f"✓ Valid click detected at data coordinates: x={event.xdata:.3f}, y={event.ydata:.3f}")
            
            if event.button == 1:  # Left click - add marker
                print("→ Processing LEFT CLICK (add marker)")
                self.add_marker(event.xdata)
            elif event.button == 3:  # Right click - remove last marker
                print("→ Processing RIGHT CLICK (remove marker)")
                self.remove_last_marker()
            else:
                print(f"→ Ignoring button {event.button}")
            
            print("=== END MOUSE EVENT ===\n")
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the clicked position."""
            if x_pos is None:
                return
            
            # Create vertical line
            line = self.ax.axvline(x=x_pos, color='orange', linestyle='--', alpha=0.8, 
                                  linewidth=1.5)
            
            # Create time label
            time_str = self.format_time(x_pos)
            text = self.ax.text(x_pos, self.ax.get_ylim()[1] * 0.95, time_str,
                               rotation=90, ha='right', va='top', color='orange',
                               fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
            
            # Store marker
            marker_tuple = (line, text)
            self.markers.append(marker_tuple)
            
            print(f"Added time marker at {time_str}")
            self.update_title()
        
        def remove_last_marker(self):
            """Remove the most recently added marker."""
            if self.markers:
                line, text = self.markers.pop()  # Remove last marker
                line.remove()
                text.remove()
                
                print(f"Removed last time marker")
                self.update_title()
            else:
                print("No markers to remove")
    
    # Create interactive handler
    interactive_handler = MouseInteractiveTimeMarkers(fig, ax, format_time_label)
    
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED (MOUSE MODE)")
    print("="*60)
    print("Instructions:")
    print("• LEFT CLICK anywhere to add time markers")
    print("• RIGHT CLICK to remove the last added marker") 
    print("• No keyboard needed - works reliably in GUI!")
    print("="*60)
    
    ax.legend()
    add_logo_watermark(fig)
    plt.tight_layout()


def plot_pressure_time_series_interactive_simple(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot using MATPLOTLIB WIDGETS (most reliable)."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    times = np.asarray(times, dtype=float)

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325
    
    # Create the base plot with extra space for buttons
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111)
    
    if use_datetime:
        from matplotlib import dates as mdates

        times_dt = _convert_times_to_datetime(times, start_dt)
        x_plot = times_dt
        x_axis_values = mdates.date2num(times_dt)
        line_inlet, = ax.plot(x_plot, inlet_pressures_barg, label='Inlet', linewidth=2, color='deepskyblue')
        line_mid,  = ax.plot(x_plot, midpoint_pressures_barg, label='Mid-point', linewidth=2, color='green')
        line_out,  = ax.plot(x_plot, outlet_pressures_barg, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            # Handle both datetime objects and numeric values
            if hasattr(x_pos, 'strftime'):
                return x_pos.strftime('%H:%M:%S')
            else:
                # x_pos is numeric (matplotlib date number), convert back to datetime
                from matplotlib.dates import num2date
                try:
                    dt_obj = num2date(x_pos)
                    return dt_obj.strftime('%H:%M:%S')
                except:
                    # Fallback: treat as hours and convert to datetime
                    hours_from_start = x_pos / 3600 if x_pos > 1000 else x_pos
                    dt_obj = start_dt + timedelta(hours=hours_from_start)
                    return dt_obj.strftime('%H:%M:%S')
    else:
        x_axis_values = times / 3600.0
        x_plot = x_axis_values
        line_inlet, = ax.plot(x_plot, inlet_pressures_barg, label='Inlet', linewidth=2, color='deepskyblue')
        line_mid, = ax.plot(x_plot, midpoint_pressures_barg, label='Mid-point', linewidth=2, color='green')
        line_out, = ax.plot(x_plot, outlet_pressures_barg, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            total_seconds = float(x_pos) * 3600.0
            hours = int(total_seconds // 3600)
            minutes = int((total_seconds % 3600) // 60)
            seconds = int(total_seconds % 60)
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'

    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')

    series_info = [
        ('Inlet', inlet_pressures_barg, line_inlet.get_color()),
        ('Mid-point', midpoint_pressures_barg, line_mid.get_color()),
        ('Outlet', outlet_pressures_barg, line_out.get_color()),
    ]
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Widget-based interactive functionality
    class WidgetTimeMarkers:
        def __init__(self, figure, axis, format_func, x_axis_values, series_info):
            self.fig = figure
            self.ax = axis
            self.format_time = format_func
            self.x_axis_values = np.asarray(x_axis_values, dtype=float)
            self.series_info = series_info
            self.markers = []  # Store marker artist dictionaries
            self.click_mode = True  # True = add, False = click to select

            # Store click position
            self.last_click_x = None

            # Styling constants for cohesive theme
            self.marker_color = '#ffd166'
            self.marker_edge = '#f7b733'
            self.marker_label_style = dict(
                rotation=90,
                ha='right',
                va='top',
                fontsize=9,
                fontweight='bold',
                color='#1b1b1d',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#fff2cc', edgecolor='#f0ad4e', linewidth=0.8, alpha=0.92)
            )
            self.button_face = '#1c1c1c'
            self.button_hover = '#383838'
            self.button_label_kwargs = dict(fontsize=8, fontweight='bold', color='#fafafa')
            
            # Connect click event to capture position
            self.fig.canvas.mpl_connect('button_press_event', self.on_click)
            
            # Create buttons at bottom
            self.create_buttons()
            
            # Set title with instructions
            self.update_title()
        
        def create_buttons(self):
            """Create matplotlib widget buttons."""
            # Adjust main plot to make room for buttons
            plt.subplots_adjust(bottom=0.18)

            button_kwargs = dict(color=self.button_face, hovercolor=self.button_hover)

            # Add marker button
            ax_add = plt.axes([0.24, 0.035, 0.16, 0.06])
            self.btn_add = Button(ax_add, 'ADD MARKER', **button_kwargs)
            self.btn_add.on_clicked(self.add_marker_at_click)
            self.btn_add.label.set(**self.button_label_kwargs)

            # Remove last button
            ax_remove = plt.axes([0.6, 0.035, 0.16, 0.06])
            self.btn_remove = Button(ax_remove, 'REMOVE LAST', **button_kwargs)
            self.btn_remove.on_clicked(self.remove_last_marker)
            self.btn_remove.label.set(**self.button_label_kwargs)

        def update_title(self):
            """Update plot title with instructions."""
            base_title = 'Interactive Pressure Time Series'
            marker_count = len(self.markers)
            instructions = f'Click on plot, then use buttons below | Markers: {marker_count}'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Capture click position."""
            if event.inaxes == self.ax and event.xdata is not None:
                self.last_click_x = event.xdata
                print(f"Click position captured: x={event.xdata:.3f}")
                print("→ Now click 'Add Marker' button to place marker here")
        
        def add_marker_at_click(self, event):
            """Add marker at last clicked position."""
            if self.last_click_x is None:
                print("✗ No click position recorded. Click on the plot first!")
                return
            
            self.add_marker(self.last_click_x)
            self.last_click_x = None  # Reset
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the specified position."""
            if x_pos is None:
                return

            # Create vertical line
            line = self.ax.axvline(x=x_pos, color=self.marker_color, linestyle='-', alpha=0.9,
                                  linewidth=2.0)
            # Add subtle outline for visibility on dark backgrounds
            outline = self.ax.axvline(x=x_pos, color=self.marker_edge, linestyle='--', alpha=0.4,
                                      linewidth=1.2)
            
            # Create time label
            time_str = self.format_time(x_pos)
            y_max = self.ax.get_ylim()[1]
            text = self.ax.text(x_pos, y_max * 0.96, time_str, **self.marker_label_style)
            
            # Determine nearest time index for the selected position
            idx = self._get_index_for_x(x_pos)

            point_artists = []
            value_labels = []
            for label, series_data, color in self.series_info:
                y_val = float(series_data[idx])
                point, = self.ax.plot([x_pos], [y_val], marker='o', markersize=5,
                                      color=color, alpha=0.95, zorder=6)
                value_annotation = self.ax.annotate(
                    f"{label}: {y_val:.2f} barg",
                    xy=(x_pos, y_val),
                    xytext=(6, 5), textcoords='offset points',
                    color=color, fontsize=8, fontweight='bold', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#1f1f1f', edgecolor=color,
                              linewidth=0.6, alpha=0.85)
                )
                point_artists.append(point)
                value_labels.append(value_annotation)

            # Store marker
            marker_artists = {
                'vline': line,
                'outline': outline,
                'time_label': text,
                'points': point_artists,
                'value_labels': value_labels
            }
            self.markers.append(marker_artists)

            print(f"✓ Added time marker at {time_str}")
            self.update_title()

        def remove_last_marker(self, event):
            """Remove the most recently added marker."""
            if self.markers:
                marker = self.markers.pop()  # Remove last marker
                marker['vline'].remove()
                marker['outline'].remove()
                marker['time_label'].remove()
                for point in marker['points']:
                    point.remove()
                for annotation in marker['value_labels']:
                    annotation.remove()

                print(f"✓ Removed last time marker")
                self.update_title()
            else:
                print("✗ No markers to remove")

        def _get_index_for_x(self, x_pos):
            """Return index in times array closest to the selected x-position."""
            x_value = float(x_pos)
            idx = int(np.argmin(np.abs(self.x_axis_values - x_value)))
            return idx

    # Create interactive handler
    interactive_handler = WidgetTimeMarkers(
        fig,
        ax,
        format_time_label,
        x_axis_values,
        series_info
    )

    # Preserve reference on the figure to prevent garbage collection of callbacks
    fig._widget_time_markers_handler = interactive_handler
    
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED (BUTTON MODE)")
    print("="*60)
    print("Instructions:")
    print("• CLICK anywhere on the plot to select position")
    print("• CLICK 'Add Marker' button to place marker at that position") 
    print("• CLICK 'Remove Last' button to remove the most recent marker")
    print("• Uses matplotlib widgets - guaranteed to work!")
    print("="*60)
    
    ax.legend()
    add_logo_watermark(fig)


def plot_mass_flow_profiles(results: dict, pipeline_config: PipelineConfig,
                            snapshot_times: list = None):
    """
    Plot mass flow rate evolution along pipeline at different times.
    Similar to pressure profiles but for mass flow.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    msol = results['mass_flows']
    nM = pipeline_config.n_nodes - 1
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create distance array for segment midpoints
    x_segments_km = (np.arange(nM) + 0.5) * dx / 1000.0
    
    # Get datetime info for labels
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        if start_dt:
            dt = start_dt + timedelta(seconds=float(times[idx]))
            label = dt.strftime('%Y-%m-%d %H:%M')
        else:
            label = f'{times[idx]/3600:.1f} hr'
        ax.plot(x_segments_km, msol[:, idx] * 3600,
                label=label, color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Mass Flow Rate (kg/h)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Mass Flow Rate Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_temperature_profile(results: dict, pipeline_config: PipelineConfig):
    """
    Plot temperature distribution along pipeline.
    Shows inlet, outlet, and time-averaged temperature profiles.
    """
    times = results['times']
    boundary_conditions = results['boundaries']
    L = pipeline_config.length
    N = pipeline_config.n_nodes
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    # Get boundary temperatures at different times
    t_plot = np.linspace(0, times[-1], 10)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(t_plot))
    
    for t, color in zip(t_plot, colors):
        T_in = boundary_conditions.Tinlet_func(t)
        T_out = boundary_conditions.Toutlet_func(t)
        # Learned temperature profile (non-linear)
        x_nodes_m = x_nodes_km * 1000  # Convert to meters
        T_profile = temperature_profile(x_nodes_m, 0, L, T_in, T_out)
        ax.plot(x_nodes_km, T_profile - 273.15,
                label=f'{t/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Temperature (°C)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Temperature Profile Along Pipeline', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_density_profiles(results: dict, pipeline_config: PipelineConfig,
                         snapshot_times: list = None):
    """
    Plot density evolution along pipeline at different times.
    Similar to pressure profiles but for density.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    psol = results['pressures']
    boundary_conditions = results['boundaries']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    
    # Get property function from results
    rho_func = results['functions']['rho']
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        t_current = times[idx]
        
        # Get temperature profile at this time
        T_in = boundary_conditions.Tinlet_func(t_current)
        T_out = boundary_conditions.Toutlet_func(t_current)
        x_nodes = np.linspace(0, L, N)
        T_nodes = temperature_profile(x_nodes, 0, L, T_in, T_out)
        
        # Compute density at each node
        rho_profile = np.array([rho_func(psol[i, idx], T_nodes[i]) for i in range(N)])
        
        ax.plot(x_nodes_km, rho_profile,
                label=f'{t_current/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Density (kg/m³)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Density Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_viscosity_profiles(results: dict, pipeline_config: PipelineConfig,
                            snapshot_times: list = None):
    """
    Plot viscosity evolution along pipeline at different times.
    Similar to pressure profiles but for viscosity.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    psol = results['pressures']
    boundary_conditions = results['boundaries']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    
    # Get viscosity function from fluid config (stored in results)
    fluid_config = results['config']['fluid']
    viscosity_func = fluid_config.viscosity_func
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        t_current = times[idx]
        
        # Get temperature profile at this time
        T_in = boundary_conditions.Tinlet_func(t_current)
        T_out = boundary_conditions.Toutlet_func(t_current)
        x_nodes = np.linspace(0, L, N)
        T_nodes = temperature_profile(x_nodes, 0, L, T_in, T_out)
        
        # Compute viscosity at each node
        viscosity_profile = np.array([viscosity_func(psol[i, idx], T_nodes[i]) for i in range(N)])
        
        # Convert to microPascal·seconds for readability
        viscosity_profile_uPas = viscosity_profile * 1e6
        
        ax.plot(x_nodes_km, viscosity_profile_uPas,
                label=f'{t_current/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Viscosity (μPa·s)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Viscosity Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_flows(results: dict):
    """
    Plots mass flow boundary conditions over time.
    """
    times = results['times']
    msol = results['mass_flows']
    boundary_conditions = results['boundaries']
    t_end = times[-1]
    
    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Mass Flow
    t_plot = np.linspace(0, t_end, 500)
    m_in_plot = np.array([boundary_conditions.inlet_flow_func(t) for t in t_plot])
    m_out_plot = np.array([boundary_conditions.outlet_flow_func(t) for t in t_plot])
    
    if start_dt:
        t_plot_dt = _convert_times_to_datetime(t_plot, start_dt)
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_plot = t_plot_dt
        x_times = times_dt
        x_label = 'Date/Time'
    else:
        x_plot = t_plot/3600
        x_times = times/3600
        x_label = 'Time (hours)'
    
    ax.plot(x_plot, m_in_plot * 3600, label='Inlet Flow (Prescribed)',
            color='#00baff', linestyle='--', linewidth=2.5)
    ax.plot(x_plot, m_out_plot * 3600, label='Outlet Flow (Prescribed)',
            color='#ff5c5c', linestyle='--', linewidth=2.5)
    ax.plot(x_times, msol[0, :] * 3600, label='Inlet Segment Flow (Model)',
            color='#00baff', linewidth=2, alpha=0.7)
    ax.plot(x_times, msol[-1, :] * 3600, label='Outlet Segment Flow (Model)',
            color='#ff5c5c', linewidth=2, alpha=0.7)
    ax.set_xlabel(x_label, fontweight='bold', color='white')
    ax.set_ylabel('Mass Flow Rate (kg/h)', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=8)
    
    ax.legend()
    ax.set_title('Boundary Mass Flow Rates', fontweight='bold', color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_temps(results: dict):
    """
    Plots temperature boundary conditions over time with matching color scheme.
    """
    times = results['times']
    boundary_conditions = results['boundaries']
    t_end = times[-1]
    
    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Temperature - use same colors as flows for consistency
    t_plot = np.linspace(0, t_end, 500)
    T_in_plot = np.array([boundary_conditions.Tinlet_func(t) for t in t_plot])
    T_out_plot = np.array([boundary_conditions.Toutlet_func(t) for t in t_plot])
    
    if start_dt:
        t_plot_dt = _convert_times_to_datetime(t_plot, start_dt)
        x_plot = t_plot_dt
        x_label = 'Date/Time'
    else:
        x_plot = t_plot/3600
        x_label = 'Time (hours)'
    
    ax.plot(x_plot, T_in_plot - 273.15, label='Inlet Temperature',
            color='#00baff', linestyle='--', linewidth=2.5)
    ax.plot(x_plot, T_out_plot - 273.15, label='Outlet Temperature',
            color='#ff5c5c', linestyle='--', linewidth=2.5)
    ax.set_xlabel(x_label, fontweight='bold', color='white')
    ax.set_ylabel('Temperature (°C)', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        _configure_datetime_axis(ax, t_plot_dt, axis='x', total_ticks=8)
    
    ax.legend()
    ax.set_title('Boundary Temperatures', fontweight='bold', color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_flows_and_temps(results: dict):
    """
    Plots both flow and temperature boundary conditions (combined for backward compatibility).
    """
    plot_boundary_flows(results)
    plot_boundary_temps(results)

def plot_mass_flow_heatmap(results: dict, pipeline_config: PipelineConfig):
    times = results['times']
    msol = results['mass_flows']
    nM = pipeline_config.n_nodes - 1
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create x-axis labels for segment midpoints
    x_mids_km = (np.arange(nM) + 0.5) * dx / 1000.0
    
    fig, ax = plt.subplots(figsize=(12,8))
    
    # We need to average time steps for a cleaner heatmap if too many
    n_times_max = 500
    n_nodes_max = 200
    
    t_plot = results['times']
    Z_plot = msol.T # Transpose to [time, space]
    
    if len(t_plot) > n_times_max:
        indices_t = np.linspace(0, len(t_plot) - 1, n_times_max).astype(int)
        t_plot = t_plot[indices_t]
        Z_plot = Z_plot[indices_t, :]
        
    if nM > n_nodes_max:
        indices_x = np.linspace(0, nM - 1, n_nodes_max).astype(int)
        x_plot_km = x_mids_km[indices_x]
        Z_plot = Z_plot[:, indices_x]
    else:
        x_plot_km = x_mids_km

    
    # Get datetime info for y-axis labels
    start_dt = results.get('simulation_start_datetime')
    
    # Create y-axis labels
    if start_dt:
        y_times = np.linspace(t_plot[0], t_plot[-1], 10)
        y_datetimes = _convert_times_to_datetime(y_times, start_dt)
        y_labels = [dt.strftime('%Y-%m-%d\n%H:%M') for dt in y_datetimes]
        y_label = 'Date/Time'
    else:
        y_labels = np.linspace(t_plot[0], t_plot[-1], 10) / 3600
        y_labels = np.round(y_labels, 1).astype(str)
        y_label = 'Time (hours)'
    y_ticks = np.linspace(0, len(t_plot) - 1, 10)
    
    # Create x-axis labels in km
    x_labels = np.linspace(x_plot_km[0], x_plot_km[-1], 10)
    x_ticks = np.linspace(0, len(x_plot_km) - 1, 10)

    sns.heatmap(Z_plot * 3600, cmap='mako', 
                cbar_kws={'label': 'Mass Flow Rate (kg/h)'}, 
                ax=ax,
                xticklabels=np.round(x_labels, 1).astype(str),
                yticklabels=y_labels
                )
    
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel(y_label, fontweight='bold', color='white')
    ax.set_title('Mass Flow Rate Evolution (Heatmap)', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_line_pack(results: dict):
    times = results['times']
    pack = results['line_pack']
    
    start_dt = results.get('simulation_start_datetime')
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(times_dt, pack/1000, linewidth=2, color='#ffcc00')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
    else:
        x_data = times/3600
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(x_data, pack/1000, linewidth=2, color='#ffcc00')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
    ax.set_ylabel('Line Pack (tonnes)', fontweight='bold', color='white')
    
    ax.set_title('Total Pipeline Inventory (Line Pack)', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()


def plot_mass_conservation(results: dict):
    times = results.get('times', np.array([]))
    conservation = results.get('conservation', {})

    if times is None or len(times) == 0:
        print("Warning: plot_mass_conservation called with empty times; skipping plot.")
        return

    # Use get(...) with fallbacks so plotting never KeyErrors
    pack_rate = np.asarray(conservation.get('pack_rate', np.zeros_like(times)))
    net_flow  = np.asarray(conservation.get('net_flow', np.zeros_like(times)))
    error     = np.asarray(conservation.get('error', np.zeros_like(times)))
    relative_error = np.asarray(conservation.get('relative_error', np.zeros_like(times)))

    # If any key was missing, log a visible message
    missing = [k for k in ('pack_rate','net_flow','error','relative_error') if k not in conservation]
    if missing:
        print(f"Warning: plot_mass_conservation: missing keys in conservation: {missing}. Using fallbacks (zeros).")

    # Ensure shapes match
    def ensure_len(a):
        a = np.asarray(a)
        if a.shape != times.shape:
            return np.resize(a, times.shape)
        return a
    pack_rate = ensure_len(pack_rate)
    net_flow = ensure_len(net_flow)
    error = ensure_len(error)
    relative_error = ensure_len(relative_error)

    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        x_label = 'Date/Time'
    else:
        x_data = times/3600
        x_label = 'Time (hours)'

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(x_data, pack_rate, label='d(Line Pack)/dt', linewidth=2)
    axes[0].plot(x_data, net_flow, label='ṁ_in - ṁ_out', linestyle='--', linewidth=2)
    axes[0].set_ylabel('Mass Rate (kg/s)', fontweight='bold', color='white')
    axes[0].legend()
    axes[0].set_title('Mass Conservation Components', fontweight='bold', color='white')

    axes[1].plot(x_data, error, color='#ff5c5c', linewidth=2)
    axes[1].set_ylabel('Absolute Error (kg/s)', fontweight='bold', color='white')
    axes[1].set_title('Mass Conservation Error', fontweight='bold', color='white')

    axes[2].plot(x_data, relative_error, color='#ffcc00', linewidth=2)
    axes[2].set_xlabel(x_label, fontweight='bold', color='white')
    axes[2].set_ylabel('Relative Error (%)', fontweight='bold', color='white')
    axes[2].set_title('Relative Mass Conservation Error', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        for ax in axes:
            _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=8)

    # Make y-limits sensible: center around zero if values are small, otherwise auto
    finite_rel = relative_error[np.isfinite(relative_error)]
    if finite_rel.size:
        max_abs = max(1.0, np.nanmax(np.abs(finite_rel)))
        axes[2].set_ylim(-0.05*max_abs, 0.05*max_abs) if max_abs <= 5 else None
    else:
        axes[2].set_ylim(-5, 5)

    add_logo_watermark(fig)
    plt.tight_layout()



def plot_pressure_heatmap(results: dict, pipeline_config: PipelineConfig):
    """
    Plot 2D pressure heatmap showing pressure evolution in space and time.
    """
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create x-axis labels for nodes
    x_nodes_km = np.arange(N) * dx / 1000.0
    
    fig, ax = plt.subplots(figsize=(12,8))
    
    # Downsample if needed for cleaner visualization
    n_times_max = 500
    n_nodes_max = 200
    
    t_plot = results['times']
    Z_plot = (psol / 1e5 - 1.01325).T  # Convert to barg and transpose to [time, space]
    
    if len(t_plot) > n_times_max:
        indices_t = np.linspace(0, len(t_plot) - 1, n_times_max).astype(int)
        t_plot = t_plot[indices_t]
        Z_plot = Z_plot[indices_t, :]
        
    if N > n_nodes_max:
        indices_x = np.linspace(0, N - 1, n_nodes_max).astype(int)
        x_plot_km = x_nodes_km[indices_x]
        Z_plot = Z_plot[:, indices_x]
    else:
        x_plot_km = x_nodes_km
    
    # Get datetime info for y-axis labels
    start_dt = results.get('simulation_start_datetime')
    
    # Create y-axis labels
    if start_dt:
        y_times = np.linspace(t_plot[0], t_plot[-1], 10)
        y_datetimes = _convert_times_to_datetime(y_times, start_dt)
        y_labels = [dt.strftime('%Y-%m-%d\n%H:%M') for dt in y_datetimes]
        y_label = 'Date/Time'
    else:
        y_labels = np.linspace(t_plot[0], t_plot[-1], 10) / 3600
        y_labels = np.round(y_labels, 1).astype(str)
        y_label = 'Time (hours)'
    y_ticks = np.linspace(0, len(t_plot) - 1, 10)
    
    # Create x-axis labels in km
    x_labels = np.linspace(x_plot_km[0], x_plot_km[-1], 10)
    x_ticks = np.linspace(0, len(x_plot_km) - 1, 10)

    sns.heatmap(Z_plot, cmap='mako', 
                cbar_kws={'label': 'Pressure (barg)'}, 
                ax=ax,
                xticklabels=np.round(x_labels, 1).astype(str),
                yticklabels=y_labels
                )
    
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel(y_label, fontweight='bold', color='white')
    ax.set_title('Pressure Evolution (Heatmap)', fontweight='bold', color='white')
    
    # Add HRM trip indicator if available (only one trip event per simulation)
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip event marker as horizontal line on the heatmap
        event = trip_events[0]  # Only take the first (and only) trip event
        event_time = event['time']
        time_idx = np.argmin(np.abs(t_plot - event_time))
        
        ax.axhline(y=time_idx, color='red', linestyle='-', alpha=0.9, linewidth=3)
        # Add text annotation at the right edge
        ax.text(len(x_plot_km)-1, time_idx, '!!! TRIP', 
               ha='right', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8),
               color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_elevation_profile(results: dict, pipeline_config: PipelineConfig):
    """
    Plot pipeline elevation profile (elevation vs distance).
    """
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Use .dz property which returns array (from CSV or uniform fallback)
    dz = pipeline_config.dz  # Always returns array of length n_nodes-1
    
    # Create distance array
    x_km = np.linspace(0, L/1000.0, N)
    
    # Calculate cumulative elevation from dz array
    z_cumulative = np.zeros(N)
    z_cumulative[1:] = np.cumsum(dz)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.fill_between(x_km, z_cumulative, alpha=0.3, color='#8B4513')
    ax.plot(x_km, z_cumulative, linewidth=2.5, color='#00baff', label='Elevation Profile')
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel('Elevation (m)', fontweight='bold', color='white')
    ax.set_title('Pipeline Elevation Profile', fontweight='bold', color='white')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    add_logo_watermark(fig)
    plt.tight_layout()

def generate_all_plots(results: dict):
    """
    Generates and shows all standard plots for a simulation result.
    """
    print("\n" + "="*80)
    print("PLOT GENERATION")
    print("="*80)
    
    # Get config objects from results
    pipeline_config = results['config']['pipeline']

    plot_pressure_profiles(results, pipeline_config)
    plot_pressure_time_series(results, pipeline_config)
    plot_pressure_heatmap(results, pipeline_config)
    plot_mass_flow_profiles(results, pipeline_config)
    plot_temperature_profile(results, pipeline_config)
    plot_density_profiles(results, pipeline_config)
    plot_viscosity_profiles(results, pipeline_config)
    plot_boundary_flows(results)
    plot_boundary_temps(results)
    plot_mass_flow_heatmap(results, pipeline_config)
    plot_line_pack(results)
    plot_elevation_profile(results, pipeline_config)
    plot_mass_conservation(results)

    plt.show()
    print("All plots generated.")


def print_summary_statistics(results: dict):
    """
    Print summary statistics from simulation.
    """
    psol = results['pressures']
    msol = results['mass_flows']
    pack = results['line_pack']
    conservation = results['conservation']
    
    # Get config objects
    pipeline_config = results['config']['pipeline']
    fluid_config = results['config']['fluid']
    operating_cond = results['config']['operating']

    print(f"\n{'='*80}")
    print("SIMULATION RESULTS SUMMARY")
    print(f"{'='*80}")

    # Get datetime info if available
    start_dt = results.get('simulation_start_datetime')
    
    print(f"\nConfiguration:")
    print(f"  Pipeline: {pipeline_config.length/1000:.1f} km, {pipeline_config.diameter*1000:.0f} mm")
    print(f"  Nodes: {pipeline_config.n_nodes}")
    print(f"  Fluid: {fluid_config.name}")
    
    if start_dt:
        times = results['times']
        end_dt = start_dt + timedelta(seconds=float(times[-1]))
        print(f"  Simulation Period: {start_dt.strftime('%Y-%m-%d %H:%M:%S')} to {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Duration: {times[-1]/3600:.2f} hours")

    print(f"\nSteady State (t=0):")
    print(f"  Inlet Pressure: {operating_cond.p_inlet/1e5 - 1.01325:.2f} barg")
    print(f"  Outlet Pressure: {operating_cond.p_outlet/1e5 - 1.01325:.2f} barg")
    print(f"  Inlet Temperature: {operating_cond.T_inlet - 273.15:.2f} °C")
    print(f"  Outlet Temperature: {operating_cond.T_outlet - 273.15:.2f} °C")
    print(f"  Mass Flow: {operating_cond.mass_flow * 3600:.2f} kg/h")

    print(f"\nTransient Results:")
    print(f"  Pressure Range: {np.min(psol)/1e5 - 1.01325:.1f} - {np.max(psol)/1e5 - 1.01325:.1f} barg")
    print(f"  Mass Flow Range: {np.min(msol)*3600:.1f} - {np.max(msol)*3600:.1f} kg/h")

    print(f"\nLine Pack Analysis:")
    print(f"  Initial: {pack[0]/1000:.1f} tonnes")
    print(f"  Final: {pack[-1]/1000:.1f} tonnes")
    print(f"  Change: {(pack[-1]-pack[0])/1000:.1f} tonnes")

    print(f"\nMass Conservation Statistics:")
    print(f"  Mean absolute error: {conservation['mean_abs_error']:.4f} kg/s")
    print(f"  Max absolute error: {conservation['max_abs_error']:.4f} kg/s")
    print(f"  RMS error: {conservation['rms_error']:.4f} kg/s")
    print(f"  Norm. mean abs error: {conservation['norm_mean_abs_error']:.4f}%")


    print(f"\nPerformance:")
    print(f"  Execution time: {results['execution_time']:.2f} seconds")
    print(f"  Time steps: {results['n_steps']}")

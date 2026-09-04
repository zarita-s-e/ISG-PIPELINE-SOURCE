# ==============================================================================
# HIGH-PERFORMANCE TRANSIENT SOLVER KERNELS (NUMBA JIT)
# ------------------------------------------------------------------------------
# This module contains the performance-critical computational kernels for the
# transient pipeline simulation. To achieve real-time or faster-than-real-time
# performance, these functions are compiled via Numba (`@njit`), which translates
# Python bytecode to optimized machine code using LLVM.
# 
# Mathematical Formulation (1D Non-Isothermal Staggered Grid):
#   - Mass Conservation: dP/dt = (ṁ_in - ṁ_out) / C
#     Where C = V * (dρ/dP) is the fluid capacitance.
#   - Momentum Conservation: dm/dt = (A/dx) * [ΔP - ΔP_fric - ΔP_grav]
#     Where ΔP_fric is the frictional loss (Haaland/Colebrook) and ΔP_grav
#     is the gravitational head (ρ * g * Δz).
# 
# Staggered Grid Topology:
#   - Pressures (P) and Temperatures (T) are evaluated at N nodes.
#   - Mass flows (m) are evaluated at N-1 segment centers.
#   - This staggered approach prevents checkerboard pressure oscillations and
#     naturally aligns with upwind flow directionality.
# 
# Adaptive Capacitance (k_c):
#   - The engine supports a dynamic capacitance multiplier (k_c) calibrated via
#     historical operational data to correct for unmodeled physical volumes 
#     (e.g., station piping, scrubbers) or thermodynamic lag.
# ==============================================================================
from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

import numpy as np
from numba import njit, prange

from .properties import temperature_profile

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

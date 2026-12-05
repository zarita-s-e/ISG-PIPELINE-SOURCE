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

# ==============================================================================
from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

import math
import numpy as np
from numba import njit, prange

from .properties import temperature_profile


@njit(cache=True)
def compute_staggered_rhs_fused(
    y: np.ndarray,
    N: int,
    m_in: float,
    m_out: float,
    T_in_t: float,
    T_out_t: float,
    T_in_syn_t: float,
    T_out_syn_t: float,
    use_damped_buried: bool,
    f_shape: np.ndarray,
    w_damp: np.ndarray,
    V_nodes: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_fallback: float,
) -> np.ndarray:
    """
    Single-pass JIT-compiled RHS kernel computing [dP/dt, dm/dt] directly from
    the uniform 2-D PVT lookup grids with exact mathematical parity to the
    modular Numba kernels (`bilinear_interp_2d_uniform`, `compute_haaland_vectorized`,
    `compute_mass_conservation_derivatives`, `compute_momentum_derivatives`).
    """
    nM = N - 1
    dydt = np.empty(2 * N - 1, dtype=np.float64)
    T_nodes = np.empty(N, dtype=np.float64)

    dT_inst = T_out_t - T_in_t
    if use_damped_buried:
        dT_syn = T_out_syn_t - T_in_syn_t
        for i in range(N):
            t_inst = T_in_t + f_shape[i] * dT_inst
            t_syn = T_in_syn_t + f_shape[i] * dT_syn
            T_nodes[i] = t_syn + w_damp[i] * (t_inst - t_syn)
    else:
        for i in range(N):
            T_nodes[i] = T_in_t + f_shape[i] * dT_inst

    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    # PART 1: Mass conservation across N pressure nodes
    for i in range(N):
        p_val = y[i]
        t_val = T_nodes[i]

        if p_val <= P_min:
            p_idx = 0
            u = 0.0
        elif p_val >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_val - P_min) * inv_dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        if t_val <= T_min:
            t_idx = 0
            v = 0.0
        elif t_val >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_val - T_min) * inv_dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        drho = (
            (1.0 - u) * (1.0 - v) * drho_dp_grid[p_idx, t_idx]
            + u * (1.0 - v) * drho_dp_grid[p_idx + 1, t_idx]
            + (1.0 - u) * v * drho_dp_grid[p_idx, t_idx + 1]
            + u * v * drho_dp_grid[p_idx + 1, t_idx + 1]
        )
        if not np.isfinite(drho) or drho <= 0.0:
            drho = 1e-10

        C_local = kc_multiplier * V_nodes[i] * drho
        inflow = m_in if i == 0 else y[N + i - 1]
        outflow = m_out if i == nM else y[N + i]
        dydt[i] = (inflow - outflow) / C_local

    # PART 2: Momentum conservation across N - 1 segments
    inv_L_seg = A / dx
    fric_geom = dx / (2.0 * D * A * A)
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1e-7
    term1 = (eps_safe / 3.7) ** 1.11
    f_inv_sqrt_rough = -1.8 * math.log10(term1 + 1e-30)
    f_rough = (1.0 / f_inv_sqrt_rough) ** 2

    for j in range(nM):
        p_j = y[j]
        p_jp1 = y[j + 1]
        p_seg = 0.5 * (p_j + p_jp1)
        t_seg = 0.5 * (T_nodes[j] + T_nodes[j + 1])

        if p_seg <= P_min:
            p_idx = 0
            u = 0.0
        elif p_seg >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_seg - P_min) * inv_dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        if t_seg <= T_min:
            t_idx = 0
            v = 0.0
        elif t_seg >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_seg - T_min) * inv_dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        w00 = (1.0 - u) * (1.0 - v)
        w10 = u * (1.0 - v)
        w01 = (1.0 - u) * v
        w11 = u * v
        p1 = p_idx + 1
        t1 = t_idx + 1

        rho_avg = (
            w00 * rho_grid[p_idx, t_idx]
            + w10 * rho_grid[p1, t_idx]
            + w01 * rho_grid[p_idx, t1]
            + w11 * rho_grid[p1, t1]
        )
        if not np.isfinite(rho_avg) or rho_avg <= 0.0:
            dydt[N + j] = 0.0
            continue

        mu_raw = (
            w00 * mu_grid[p_idx, t_idx]
            + w10 * mu_grid[p1, t_idx]
            + w01 * mu_grid[p_idx, t1]
            + w11 * mu_grid[p1, t1]
        )
        mu_safe = mu_raw if (np.isfinite(mu_raw) and mu_raw > 0.0) else mu_fallback

        m_j = y[N + j]
        re = abs(m_j) * D / (A * mu_safe)
        if not np.isfinite(re):
            f_val = f_rough
        elif re >= 2300.0:
            f_inv_sqrt = -1.8 * math.log10(term1 + 6.9 / re + 1e-30)
            f_val = (1.0 / f_inv_sqrt) ** 2
        elif re >= 1e-3:
            f_val = 64.0 / re
        else:
            f_val = 0.0

        friction_term = (f_val * fric_geom / rho_avg) * m_j * abs(m_j)
        gravity_term = rho_avg * g * dz_array[j]
        dydt[N + j] = inv_L_seg * (p_j - p_jp1 - friction_term - gravity_term)

    return dydt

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

def compute_node_volume_weights(
    n_nodes: int,
    endpoint_half_volume: bool = True,
) -> np.ndarray:
    """
    Compute nodal finite-volume weights w of shape (N,).

    When `endpoint_half_volume=True` (default):
        w = [0.5, 1.0, ..., 1.0, 0.5] for N >= 2 (and [1.0] for N == 1),
    so that sum(w) * A * dx == A * L identically.

    When `endpoint_half_volume=False` (legacy ablation):
        w = [1.0, 1.0, ..., 1.0] (effective volume N/(N-1) * A * L).
    """
    if n_nodes <= 0:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
    weights = np.ones(n_nodes, dtype=np.float64)
    if endpoint_half_volume and n_nodes >= 2:
        weights[0] = 0.5
        weights[-1] = 0.5
    return weights


def compute_node_volumes(
    pipeline_config: PipelineConfig,
    endpoint_half_volume: bool = True,
) -> np.ndarray:
    """
    Compute nodal control volumes V_i = w_i * A * dx [m^3] of shape (N,).
    When `endpoint_half_volume=True`, sum(V_i) == A * L identically.
    """
    weights = compute_node_volume_weights(
        pipeline_config.n_nodes, endpoint_half_volume=endpoint_half_volume
    )
    return weights * (pipeline_config.area * pipeline_config.dx)


def resolve_spatial_damping_weights(
    n_nodes: int,
    spatial_damping_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Return spatial diurnal damping weights d(s_i) in [0, 1] of shape (N,) for
    `thermal_mode="pchip_damped_buried"`.

    Delegates to `engine.thermal_model.compute_buried_damping_weights` when
    no custom array is passed:
    - d[0] = d[N-1] = 1.0 applies full instantaneous station temperatures at the inlet & outlet stations.
    - Interior nodes decay exponentially toward 0.0 so buried pipe segments track the
      24h low-pass / synoptic temperature profile instead of artificial mid-line breathing.
    """
    if spatial_damping_weights is not None:
        w = np.ascontiguousarray(spatial_damping_weights, dtype=np.float64).ravel()
        if w.shape != (n_nodes,):
            raise ValueError(
                f"spatial_damping_weights must have shape ({n_nodes},), got {w.shape}"
            )
        return w
    if n_nodes <= 1:
        return np.ones(max(n_nodes, 0), dtype=np.float64)
    from .thermal_model import compute_buried_damping_weights
    s_nodes = np.linspace(0.0, 1.0, n_nodes, dtype=np.float64)
    return np.ascontiguousarray(compute_buried_damping_weights(s_nodes), dtype=np.float64)


def evaluate_temperature_field(
    times: np.ndarray,
    pipeline_config: PipelineConfig,
    boundary_conditions: BoundaryConditions,
    thermal_mode: str = "pchip_instant",
    spatial_damping_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluate the exact spatiotemporal nodal temperature matrix T[i, k] [K] of
    shape `(N, len(times))` matching the ODE RHS spatial thermal closure.
    """
    if thermal_mode not in VALID_THERMAL_MODES:
        raise ValueError(
            f"Unsupported thermal_mode {thermal_mode!r}. Expected one of {VALID_THERMAL_MODES}."
        )

    N = pipeline_config.n_nodes
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    s_nodes = np.linspace(0.0, 1.0, N)
    from .properties import _pchip_model
    f_shape = np.ascontiguousarray(_pchip_model(s_nodes), dtype=np.float64)

    T_in = eval_boundary_over_times(boundary_conditions.Tinlet_func, t_arr)
    T_out = eval_boundary_over_times(boundary_conditions.Toutlet_func, t_arr)
    T_inst = T_in[None, :] + f_shape[:, None] * (T_out - T_in)[None, :]

    if thermal_mode == "pchip_instant":
        return np.ascontiguousarray(T_inst, dtype=np.float64)

    T_in_syn_fn = (
        boundary_conditions.Tinlet_synoptic_func
        if boundary_conditions.Tinlet_synoptic_func is not None
        else boundary_conditions.Tinlet_func
    )
    T_out_syn_fn = (
        boundary_conditions.Toutlet_synoptic_func
        if boundary_conditions.Toutlet_synoptic_func is not None
        else boundary_conditions.Toutlet_func
    )
    T_in_syn = eval_boundary_over_times(T_in_syn_fn, t_arr)
    T_out_syn = eval_boundary_over_times(T_out_syn_fn, t_arr)
    T_syn = T_in_syn[None, :] + f_shape[:, None] * (T_out_syn - T_in_syn)[None, :]

    w_damp = resolve_spatial_damping_weights(N, spatial_damping_weights)
    T_field = T_syn + w_damp[:, None] * (T_inst - T_syn)
    return np.ascontiguousarray(T_field, dtype=np.float64)


@njit(cache=True, parallel=True)
def compute_line_pack_kernel(
    p_solution: np.ndarray,
    rho_grid: np.ndarray,  # Pre-computed densities [N × T]
    V_node: float,
    endpoint_half_volume: bool = True,
) -> np.ndarray:
    """
    JIT-compiled parallel line pack computation with staggered endpoint
    half-volume weighting w = [0.5, 1.0, ..., 1.0, 0.5].

    Args:
        p_solution: Pressure at nodes over time [N × T]
        rho_grid: Pre-computed densities at nodes over time [N × T]
        V_node: Nominal interior cell volume A * dx [m³]
        endpoint_half_volume: When True (default), applies 0.5 weight to
            boundary nodes i=0 and i=N-1 (for N >= 2) so total volume == A * L.
            Set False for legacy full-cell comparison.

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
                if endpoint_half_volume and N >= 2 and (i == 0 or i == N - 1):
                    total_mass += rho_i * (0.5 * V_node)
                else:
                    total_mass += rho_i * V_node
        pack[j] = total_mass

    return pack

def create_capacitance_function(
    pipeline_config: PipelineConfig,
    drho_dp_func: Callable,
    kc_multiplier: float = 1.0,
    endpoint_half_volume: bool = True,
) -> Callable:
    """
    Create capacitance function for mass conservation equation.

    PHYSICAL MEANING OF CAPACITANCE:
    ---------------------------------
    Capacitance C relates pressure change to net mass flow:
        dP/dt = (ṁ_in - ṁ_out) / C

    DERIVATION (staggered finite volume):
        C_i = k_c · V_i · (dρ/dP)_T
        V_i = w_i · A · dx,  w = [0.5, 1.0, ..., 1.0, 0.5]  =>  Σ V_i = A · L

    Args:
        pipeline_config: Pipeline geometry
        drho_dp_func: Function returning dρ/dP(P, T)
        kc_multiplier: Scalar capacitance multiplier k_c
        endpoint_half_volume: When True (default), uses half-cell boundary
            volumes so Σ V_i = A * L identically. Set False for legacy ablation.

    Returns:
        Function C(p, T) returning capacitance [kg/Pa]
    """
    N = pipeline_config.n_nodes
    A = pipeline_config.area
    dx = pipeline_config.dx
    V_nom = A * dx
    weights = compute_node_volume_weights(N, endpoint_half_volume=endpoint_half_volume)
    V_nodes = weights * V_nom
    k_val = float(kc_multiplier)

    def capacitance_func(p, T):
        """
        Computes C_i = k_c * w_i * A * dx * (dρ/dP)_i
        """
        is_scalar = np.isscalar(p) and np.isscalar(T)
        drho_dp = drho_dp_func(p, T)

        # Handle vectorized case
        drho_dp_arr = np.atleast_1d(np.asarray(drho_dp, dtype=np.float64))

        # Replace non-finite or non-positive values
        drho_dp_arr = np.where(
            (np.isfinite(drho_dp_arr) & (drho_dp_arr > 0.0)),
            drho_dp_arr,
            1e-10,
        )

        if is_scalar or (drho_dp_arr.shape == (1,) and N > 1):
            return float(k_val * V_nom * drho_dp_arr[0])

        if drho_dp_arr.shape == (N,):
            result = k_val * V_nodes * drho_dp_arr
        elif drho_dp_arr.ndim == 2 and drho_dp_arr.shape[0] == N:
            result = k_val * V_nodes[:, None] * drho_dp_arr
        else:
            result = k_val * V_nom * drho_dp_arr

        if result.shape == (1,):
            return float(result[0])
        return result

    capacitance_func.volume_weights = weights
    capacitance_func.node_volumes = V_nodes
    capacitance_func.endpoint_half_volume = bool(endpoint_half_volume)
    return capacitance_func

def create_rhs_function(
    pipeline_config: PipelineConfig,
    fluid_config: FluidConfig,
    boundary_conditions: BoundaryConditions,
    rho_func: Callable,
    friction_func: Callable,
    capacitance_func: Callable,
    kc_multiplier: float = 1.0,
    g: float = 9.80665,
    thermal_mode: str = "pchip_instant",
    spatial_damping_weights: Optional[np.ndarray] = None,
    fused_pvt: Optional[Dict[str, Any]] = None,
    roughness_multiplier: float = 1.0,
) -> Callable:
    """
    Create right-hand side function for the ODE system.

    GOVERNING EQUATIONS (NON-ISOTHERMAL):
    -------------------------------------
    We have 2N-1 state variables in a vector 'y':
    - N pressures: P[0], P[1], ..., P[N-1] at nodes
    - N-1 mass flows: m[0], m[1], ..., m[N-2] between nodes

    The ODE solver needs a function that computes dy/dt = f(t, y).

    At each time 't', we first compute the temperature profile T(x, t) under
    `thermal_mode`:
    - `"pchip_instant"`: T_i(t) = T_in(t) + f_shape(s_i) * [T_out(t) - T_in(t)]
    - `"pchip_damped_buried"`: endpoints track instantaneous station temperatures
      while buried interior nodes follow the 24h low-pass / synoptic PCHIP closure.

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
    if thermal_mode not in VALID_THERMAL_MODES:
        raise ValueError(
            f"Unsupported thermal_mode {thermal_mode!r}. Expected one of {VALID_THERMAL_MODES}."
        )

    # Extract parameters
    N = pipeline_config.n_nodes
    nM = N - 1  # Number of mass flow segments
    A = pipeline_config.area
    D = pipeline_config.diameter
    dx = pipeline_config.dx
    dz = pipeline_config.dz

    # Boundary condition functions
    m_in_func = boundary_conditions.inlet_flow_func
    m_out_func = boundary_conditions.outlet_flow_func
    T_in_func = boundary_conditions.Tinlet_func
    T_out_func = boundary_conditions.Toutlet_func

    use_damped_buried = (thermal_mode == "pchip_damped_buried")
    if use_damped_buried:
        T_in_syn_func = (
            boundary_conditions.Tinlet_synoptic_func
            if boundary_conditions.Tinlet_synoptic_func is not None
            else T_in_func
        )
        T_out_syn_func = (
            boundary_conditions.Toutlet_synoptic_func
            if boundary_conditions.Toutlet_synoptic_func is not None
            else T_out_func
        )
        w_damp = resolve_spatial_damping_weights(N, spatial_damping_weights)
    else:
        T_in_syn_func = None
        T_out_syn_func = None
        w_damp = None

    # Pre-calculate node positions and normalized shape function for temperature profile
    # Pre-computing f_shape avoids calling the PCHIP interpolator inside the ODE solver loop
    s_nodes = np.linspace(0.0, 1.0, N)
    from .properties import _pchip_model
    f_shape = np.ascontiguousarray(_pchip_model(s_nodes), dtype=np.float64)

    # Pre-allocate elevation array once in closure scope
    if hasattr(dz, '__len__') and len(dz) == nM:
        dz_array = np.ascontiguousarray(dz, dtype=np.float64)
    else:
        dz_array = np.full(nM, float(dz), dtype=np.float64)

    state_dim = 2 * N - 1

    # Fast fused single-pass Numba RHS path when uniform PVT grids are supplied
    if fused_pvt is not None:
        P_min = float(fused_pvt["P_min"])
        dP = float(fused_pvt["dP"])
        nP = int(fused_pvt["nP"])
        T_min = float(fused_pvt["T_min"])
        dT = float(fused_pvt["dT"])
        nT = int(fused_pvt["nT"])
        rho_grid = np.ascontiguousarray(fused_pvt["rho_grid"], dtype=np.float64)
        drho_dp_grid = np.ascontiguousarray(fused_pvt["drho_dp_grid"], dtype=np.float64)
        mu_grid = np.ascontiguousarray(fused_pvt["mu_grid"], dtype=np.float64)
        eps_D = (pipeline_config.roughness * float(roughness_multiplier)) / D
        mu_fallback = (
            float(fluid_config.viscosity)
            if (
                fluid_config.viscosity is not None
                and np.isfinite(fluid_config.viscosity)
                and fluid_config.viscosity > 0.0
            )
            else 1.2e-5
        )
        if hasattr(capacitance_func, "node_volumes"):
            V_nodes_arr = np.ascontiguousarray(capacitance_func.node_volumes, dtype=np.float64)
        else:
            V_nodes_arr = np.ascontiguousarray(
                compute_node_volumes(pipeline_config, endpoint_half_volume=True),
                dtype=np.float64,
            )
        w_damp_arr = (
            np.ascontiguousarray(w_damp, dtype=np.float64)
            if w_damp is not None
            else np.ones(N, dtype=np.float64)
        )
        kc_f = float(kc_multiplier)

        def rhs_fused(t: float, y: np.ndarray) -> np.ndarray:
            T_in_t = float(T_in_func(t))
            T_out_t = float(T_out_func(t))
            if use_damped_buried:
                T_in_syn_t = float(T_in_syn_func(t))
                T_out_syn_t = float(T_out_syn_func(t))
            else:
                T_in_syn_t = T_in_t
                T_out_syn_t = T_out_t
            m_in = float(m_in_func(t))
            m_out = float(m_out_func(t))
            return compute_staggered_rhs_fused(
                y,
                N,
                m_in,
                m_out,
                T_in_t,
                T_out_t,
                T_in_syn_t,
                T_out_syn_t,
                use_damped_buried,
                f_shape,
                w_damp_arr,
                V_nodes_arr,
                dz_array,
                A,
                D,
                dx,
                eps_D,
                kc_f,
                g,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
                mu_fallback,
            )

        return rhs_fused

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        """
        RIGHT-HAND SIDE FUNCTION for the ODE system.
        """
        p = y[:N]    # Extract pressures at N nodes [Pa]
        m = y[N:]    # Extract mass flows in N-1 segments [kg/s]

        # Compute current temperature profile T(x, t)
        T_in_t = float(T_in_func(t))
        T_out_t = float(T_out_func(t))
        T_inst = T_in_t + f_shape * (T_out_t - T_in_t)

        if use_damped_buried:
            T_in_syn_t = float(T_in_syn_func(t))
            T_out_syn_t = float(T_out_syn_func(t))
            T_syn = T_in_syn_t + f_shape * (T_out_syn_t - T_in_syn_t)
            T_nodes = T_syn + w_damp * (T_inst - T_syn)
        else:
            T_nodes = T_inst

        # Current boundary mass flows
        m_in = float(m_in_func(t))
        m_out = float(m_out_func(t))

        # PART 1: dP/dt from mass conservation
        capacitance_values = capacitance_func(p, T_nodes)
        dpdt = compute_mass_conservation_derivatives(
            p, m, m_in, m_out, T_nodes, capacitance_values
        )

        # PART 2: dm/dt from momentum conservation
        T_avg_segments = 0.5 * (T_nodes[:-1] + T_nodes[1:])
        p_avg_segments = 0.5 * (p[:-1] + p[1:])

        rho_values = rho_func(p_avg_segments, T_avg_segments)
        f_values = friction_func(m, p_avg_segments, T_avg_segments)

        dmdt = compute_momentum_derivatives(
            p, m, T_nodes, rho_values, f_values, dz_array, A, D, dx, g
        )

        dydt = np.empty(state_dim, dtype=np.float64)
        dydt[:N] = dpdt
        dydt[N:] = dmdt
        return dydt

    return rhs

import numpy as np
import CoolProp.CoolProp as CP
from dataclasses import dataclass
from typing import Callable, Optional

# ==================================================================================
# SECTION 1: CONFIGURATION DATA STRUCTURES
# ==================================================================================
# These dataclasses organize all the input parameters needed for the simulation.
#
# WHY USE DATACLASSES?
# --------------------
# 1. Type safety: Catches errors early (e.g., passing string instead of float)
# 2. Self-documenting: Parameter names and types are clear
# 3. Easy initialization: Automatic __init__ method
# 4. Immutability option: Can freeze to prevent accidental modification
# 5. Better IDE support: Autocomplete and type checking
#
# HOW TO CREATE AN INSTANCE:
# --------------------------
# pipeline = PipelineConfig(
#     length=450000.0,      # 450 km
#     diameter=0.9144,      # 36 inches = 0.9144 m
#     roughness=0.000045,   # Commercial steel
#     elevation_change=0.0,
#     n_nodes=501           # Discretization
# )

@dataclass
class DataFilesConfig:
    """
    Configuration for EXTERNAL DATA FILES.
    
    WHY EXTERNAL FILES?
    -------------------
    - PVT (Pressure-Volume-Temperature) properties: Computing gas properties
      (density, viscosity, compressibility) using CoolProp is slow during simulation.
      We pre-compute them on a grid and save to NPZ format for fast lookup.
    
    - Elevation profile: Real pipelines have variable terrain. Loading elevation
      data from survey allows accurate gravity effect calculations.
    
    FILE FORMATS:
    -------------
    - PVT file (.npz): NumPy compressed archive with:
        * P_grid: Pressure grid points [Pa]
        * T_grid: Temperature grid points [K]
        * rho_grid: Density values [kg/m³] at (P, T) grid
        * mu_grid: Viscosity values [Pa·s] at (P, T) grid
        * drho_dp_grid: Density derivative [kg/m³/Pa] at (P, T) grid
    
    - Elevation file (.csv): Comma-separated values with columns:
        * x: Distance along pipeline [m]
        * z: Elevation above reference [m]
    
    Attributes:
        pvt_lookup_file: Path to NPZ file with pre-computed gas properties
                        Example: 'lookup_tables/methane_pvt.npz'
        elevation_file: Path to CSV file with pipeline elevation profile
                       Example: 'Elevation Survey/elevation_data.csv'
    """
    pvt_lookup_file: str
    elevation_file: str


@dataclass
class PipelineConfig:
    """
    Physical GEOMETRY and MATERIAL properties of the pipeline.
    
    This defines the physical pipeline we're simulating.
    
    WHY EACH PARAMETER MATTERS:
    ---------------------------
    - length: Determines travel time of pressure waves and flow disturbances
    - diameter: Affects flow capacity, friction, and pressure drop
    - roughness: Determines friction factor (smooth = less friction)
    - elevation_change: Gravity effects (uphill = harder to push gas)
    - n_nodes: Spatial resolution (more nodes = more accurate but slower)
    
    Attributes:
        length: Total pipeline length [m]
                Example: 450,000 m = 450 km
                Typical range: 10 km to 1000+ km for transmission lines
        
        diameter: Internal pipe diameter [m]
                  Example: 0.9144 m = 36 inches
                  Typical range: 0.3 m (12") to 1.4 m (56") for gas transmission
        
        roughness: Absolute wall roughness [m]
                   This is the average height of surface imperfections
                   Example: 0.000045 m = 0.045 mm (commercial steel)
                   Typical values:
                     - 0.0000015 m: Drawn tubing (very smooth)
                     - 0.000045 m: Commercial steel (new)
                     - 0.00015 m: Rusty/corroded steel
                     - 0.0015 m: Very rough, old pipe
        
        elevation_change: Net elevation change inlet to outlet [m]
                         Positive = uphill (outlet higher than inlet)
                         Negative = downhill (outlet lower than inlet)
                         Example: 289 m (outlet is 289 m higher)
                         NOTE: This is for uniform slope. Use dz_array for variable elevation.
        
        n_nodes: Number of spatial discretization points
                 The pipeline is divided into (n_nodes - 1) segments
                 Example: 501 nodes → 500 segments
                 Trade-off:
                   - More nodes: Better accuracy, captures details
                   - Fewer nodes: Faster computation
                 Rule of thumb: Use enough nodes so dx < 1 km
        
        dz_array: Variable elevation change per segment [m] (optional)
                  If provided, this overrides the uniform elevation_change
                  Array length must be (n_nodes - 1)
                  Example: dz_array[i] = elevation change from node i to node i+1
                  This allows realistic terrain modeling from survey data
    """
    length: float
    diameter: float
    roughness: float
    elevation_change: float  # Keep for backward compatibility
    n_nodes: int
    dz_array: Optional[np.ndarray] = None  # NEW: Variable elevation per segment

    @property
    def area(self) -> float:
        """
        Calculate pipe cross-sectional area [m²].
        
        WHY WE NEED THIS:
        -----------------
        Area is used to convert between velocity and mass flow:
            mass_flow = density × velocity × area
            ṁ = ρ × v × A
        
        FORMULA:
        --------
        For a circular pipe: A = π × D² / 4
        
        EXAMPLE:
        --------
        Diameter = 0.9144 m (36 inch)
        Area = π × (0.9144)² / 4 = 0.6567 m²
        """
        return np.pi * self.diameter**2 / 4

    @property
    def dx(self) -> float:
        """
        Calculate segment length (spatial step size) [m].
        
        WHY WE NEED THIS:
        -----------------
        The pipeline is discretized into (n_nodes - 1) equal segments.
        Each segment has length dx = L / (n_nodes - 1).
        
        This appears in:
        - Friction calculations: pressure drop over distance dx
        - Control volume size: V = A × dx
        - Spatial derivatives: ∂/∂x ≈ Δ/dx
        
        EXAMPLE:
        --------
        Length = 450,000 m, n_nodes = 501
        dx = 450,000 / (501 - 1) = 450,000 / 500 = 900 m
        So each segment is 900 m long.
        
        TRADE-OFF:
        ----------
        - Smaller dx (more nodes): Better spatial resolution, more accurate
        - Larger dx (fewer nodes): Faster computation, uses less memory
        """
        return self.length / (self.n_nodes - 1) if self.n_nodes > 1 else self.length

    @property
    def dz(self) -> np.ndarray:
        """
        Get elevation change per segment [m].
        
        Returns array of length (n_nodes - 1) with elevation change for each segment.
        
        TWO MODES:
        ----------
        1. Variable elevation (if dz_array provided):
           Use actual terrain data from elevation survey
           dz_array[i] = z[i+1] - z[i] for each segment
           
        2. Uniform elevation (default):
           Distribute total elevation_change equally over all segments
           Each segment has dz = elevation_change / (n_nodes - 1)
        
        SIGN CONVENTION:
        ----------------
        Positive dz: Uphill (elevation increases)
        Negative dz: Downhill (elevation decreases)
        Zero dz: Horizontal segment
        
        PHYSICAL EFFECT:
        ----------------
        Elevation change creates gravity pressure drop:
            ΔP_gravity = ρ × g × Δz
        
        Uphill flow requires higher pressure to overcome gravity.
        Downhill flow is assisted by gravity.
        
        EXAMPLE:
        --------
        Total elevation change = 289 m, n_nodes = 501
        Uniform case: each segment dz = 289/500 = 0.578 m
        """
        if self.dz_array is not None:
            return self.dz_array
        else:
            # Fallback to uniform elevation change
            return np.full(self.n_nodes - 1, 
                          self.elevation_change / (self.n_nodes - 1) if self.n_nodes > 1 else self.elevation_change)

@dataclass
class FluidConfig:
    """Thermophysical properties of the gas."""
    name: str
    viscosity: Optional[float] = None  # CHANGED: Now optional, can use NPZ data
    viscosity_func: Optional[Callable] = None  # NEW: Function for variable viscosity

    @property
    def molar_mass(self) -> float:
        return CP.PropsSI('M', self.name)

    @property
    def specific_gas_constant(self) -> float:
        return CP.PropsSI('GAS_CONSTANT', self.name) / self.molar_mass

@dataclass
class OperatingConditions:
    """
    Steady-state operating point of the pipeline.

    These define the initial equilibrium state (t=0) from which transients start.
    The steady-state solver will adjust mass_flow to match the pressure
    and temperature boundary conditions.

    Attributes:
        mass_flow: Steady-state mass flow rate [kg/s] (initial guess)
        p_inlet: Inlet pressure [Pa] at t=0
        p_outlet: Outlet pressure [Pa] at t=0
        T_inlet: Inlet temperature [K] at t=0
        T_outlet: Outlet temperature [K] at t=0
        hrm_trip_pressure: HRM trip pressure threshold [Pa] (optional)
    """
    mass_flow: float
    p_inlet: float
    p_outlet: float
    T_inlet: float
    T_outlet: float
    hrm_trip_pressure: float = None


@dataclass
class SimulationConfig:
    """
    Numerical simulation settings.

    These control the accuracy and computational efficiency of the simulation.

    Attributes:
        t_end: Total simulation time [s]
        rtol: Relative tolerance for ODE solver (typical: 1e-4 to 1e-6)
        atol: Absolute tolerance for ODE solver (typical: 1e-4 to 1e-6)
        max_step: Maximum time step [s] - prevents solver from taking huge steps
        use_lookup_table: If True, pre-compute gas properties for speed
                          (NOTE: Will be auto-disabled for non-isothermal)
        use_lru_cache: If True, cache friction factor calculations
        lookup_table_points: Number of points in property lookup table
    """
    t_end: float
    rtol: float = 1e-4
    atol: float = 1e-4
    max_step: float = 60.0
    use_lookup_table: bool = True
    use_lru_cache: bool = True
    lookup_table_points: int = 2000


@dataclass
class BoundaryConditions:
    """
    Time-dependent boundary conditions at pipeline ends.

    These are functions of time that return mass flow rates and temperatures.

    Attributes:
        inlet_flow_func: Function f(t) returning inlet mass flow [kg/s]
        outlet_flow_func: Function f(t) returning outlet mass flow [kg/s]
        Tinlet_func: Function f(t) returning inlet temperature [K]
        Toutlet_func: Function f(t) returning outlet temperature [K]
    """
    inlet_flow_func: Callable[[float], float]
    outlet_flow_func: Callable[[float], float]
    Tinlet_func: Callable[[float], float]
    Toutlet_func: Callable[[float], float]


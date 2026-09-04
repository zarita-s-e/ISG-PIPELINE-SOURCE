"""
===============================================================================
      ____  _      _    ____  ____  _____  ____  
     / ___|| |    / \  / ___|/ ___|| ____|/ ___| 
     \___ \| |   / _ \ \___ \\___ \|  _|  \___ \ 
      ___) | |__/ ___ \ ___) |___) | |___  ___) |
     |____/|____/_/   \_\____/|____/|_____||____/ 
                                                 
             PIPELINE CONFIGURATION DATA STRUCTURES          
===============================================================================

This module defines the strictly typed structural backbone of the simulator.
It uses Python Dataclasses to encapsulate the geometric, thermodynamic, and 
operational configuration of the pipeline.

Engineering Context:
By centralizing the configuration into discrete, typed objects, we guarantee 
that the ODE solvers and transient kernels receive physically consistent 
parameters. This approach prevents common engineering errors (like mixing 
units or passing null values for required dimensions) and self-documents the 
expected ranges for each physical variable.
===============================================================================
"""
import numpy as np
import CoolProp.CoolProp as CP
from dataclasses import dataclass
from typing import Callable, Optional

@dataclass
class DataFilesConfig:
    """
    Configuration for external data resources vital to the simulation.
    
    Context:
    1. PVT Properties: Dynamic calculation of the Helmholtz Energy Equation of 
       State (HEOS) is extremely slow. We rely on pre-computed NPZ lookup tables.
    2. Elevation: Real terrain dictates gravity effects in the momentum equation.
       We load highly granular survey data (CSV) for accurate hydrostatic head.

    Attributes
    ----------
    pvt_lookup_file : str
        Path to the `.npz` file containing the Pressure-Temperature grids and 
        the associated density/viscosity properties.
    elevation_file : str
        Path to the `.csv` file detailing distance (`x`) vs elevation (`z`).
    """
    pvt_lookup_file: str
    elevation_file: str


@dataclass
class PipelineConfig:
    """
    Physical geometry and topological discretization of the pipeline network.
    
    Context:
    The length, diameter, and roughness dictate the flow resistance (friction) 
    and total volume (capacitance/linepack). The pipeline is discretized into 
    N nodes using the Method of Lines (MoL). 

    Attributes
    ----------
    length : float
        Total pipeline length [m]. (e.g., 450000.0 for 450 km).
    diameter : float
        Internal pipe diameter [m]. Determines the flow cross-sectional area.
    roughness : float
        Absolute wall roughness [m]. Key parameter for the Haaland friction factor.
    elevation_change : float
        Net elevation change from inlet to outlet [m]. Positive means uphill.
        (Maintained for backward compatibility; dz_array is preferred).
    n_nodes : int
        Number of spatial discretization points (nodes). The pipeline is divided 
        into (n_nodes - 1) momentum control volumes.
    dz_array : np.ndarray, optional
        Array of length (n_nodes - 1) representing the highly variable elevation 
        change per discrete segment [m]. Overrides elevation_change if present.
    """
    length: float
    diameter: float
    roughness: float
    elevation_change: float
    n_nodes: int
    dz_array: Optional[np.ndarray] = None

    @property
    def area(self) -> float:
        """
        Computes the internal cross-sectional area of the pipeline.
        Required for converting mass flow [kg/s] into flow velocity [m/s].
        """
        return np.pi * self.diameter**2 / 4

    @property
    def dx(self) -> float:
        """
        Computes the spatial step size (dx) between computational nodes.
        Critical for the spatial derivatives (∂P/∂x) in the conservation equations.
        """
        return self.length / (self.n_nodes - 1) if self.n_nodes > 1 else self.length

    @property
    def dz(self) -> np.ndarray:
        """
        Retrieves or interpolates the elevation change (Δz) per control volume.
        Determines the gravity source term in the momentum equation.
        """
        if self.dz_array is not None:
            return self.dz_array
        else:
            return np.full(self.n_nodes - 1, 
                          self.elevation_change / (self.n_nodes - 1) if self.n_nodes > 1 else self.elevation_change)

@dataclass
class FluidConfig:
    """
    Thermodynamic identity and properties of the working fluid.
    
    Attributes
    ----------
    name : str
        The fluid identifier (e.g., 'Methane' or the mixture string).
    viscosity : float, optional
        Fallback constant dynamic viscosity [Pa·s] if variable viscosity fails.
    viscosity_func : Callable, optional
        Vectorized function evaluating viscosity over pressure and temperature.
    """
    name: str
    viscosity: Optional[float] = None
    viscosity_func: Optional[Callable] = None

    @property
    def molar_mass(self) -> float:
        """Retrieves the molar mass [kg/mol] directly from CoolProp."""
        return CP.PropsSI('M', self.name)

    @property
    def specific_gas_constant(self) -> float:
        """Calculates the specific gas constant R_specific = R_universal / M."""
        return CP.PropsSI('GAS_CONSTANT', self.name) / self.molar_mass

@dataclass
class OperatingConditions:
    """
    Steady-state boundary conditions defining the initial equilibrium point (t=0).

    Context:
    Before a transient starts, the pipeline must be perfectly balanced. These 
    parameters seed the steady-state boundary value problem.

    Attributes
    ----------
    mass_flow : float
        Initial guess (or fixed value) for steady-state mass flow rate [kg/s].
    p_inlet : float
        Steady-state inlet boundary pressure [Pa].
    p_outlet : float
        Target steady-state outlet boundary pressure [Pa].
    T_inlet : float
        Steady-state inlet boundary temperature [K].
    T_outlet : float
        Steady-state outlet boundary temperature [K].
    hrm_trip_pressure : float, optional
        Operational safety limit representing a downstream trip setpoint [Pa].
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
    Numerical tuning parameters for the ODE integration engine.

    Attributes
    ----------
    t_end : float
        Total physical time to simulate [s].
    rtol : float, default=1e-4
        Relative error tolerance for the adaptive step-size controller (RK45).
    atol : float, default=1e-4
        Absolute error tolerance.
    max_step : float, default=60.0
        Maximum permitted time step [s]. Limits solver aggression during 
        pseudo-steady periods to ensure output fidelity.
    use_lookup_table : bool, default=True
        Flag to enable/disable fast NPZ property lookups.
    use_lru_cache : bool, default=True
        Legacy flag for friction caching.
    lookup_table_points : int, default=2000
        Resolution metric for property grid generation.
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
    Continuous temporal functions acting as transient boundary constraints.

    Context:
    The ODE solver demands continuous functions (not discrete tables) to evaluate 
    the system state at arbitrary fractional time-steps.

    Attributes
    ----------
    inlet_flow_func : Callable[[float], float]
        f(t) returning mass flow [kg/s] at the inlet.
    outlet_flow_func : Callable[[float], float]
        f(t) returning mass flow [kg/s] at the outlet.
    Tinlet_func : Callable[[float], float]
        f(t) returning temperature [K] at the inlet.
    Toutlet_func : Callable[[float], float]
        f(t) returning temperature [K] at the outlet.
    """
    inlet_flow_func: Callable[[float], float]
    outlet_flow_func: Callable[[float], float]
    Tinlet_func: Callable[[float], float]
    Toutlet_func: Callable[[float], float]

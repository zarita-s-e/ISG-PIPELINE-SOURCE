r"""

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
from typing import Callable, Optional, Tuple

VALID_SOLVER_METHODS: Tuple[str, ...] = ("RK45", "BDF", "Radau")
VALID_THERMAL_MODES: Tuple[str, ...] = ("pchip_instant", "pchip_damped_buried")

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

    @property
    def geometric_volume(self) -> float:
        """Exact geometric internal pipe volume A * L [m^3]."""
        return float(self.area * self.length)

    @property
    def node_volume_weights(self) -> np.ndarray:
        """
        Staggered finite-volume endpoint half-cell weights w = [0.5, 1, ..., 1, 0.5].
        Guarantees sum(w) * A * dx == A * L identically for all n_nodes >= 1.
        """
        w = np.ones(self.n_nodes, dtype=np.float64)
        if self.n_nodes >= 2:
            w[0] = 0.5
            w[-1] = 0.5
        return w

    @property
    def node_volumes(self) -> np.ndarray:
        """Nodal control volumes V_i = w_i * A * dx [m^3] summing to A * L."""
        return self.node_volume_weights * (self.area * self.dx)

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
    outlet_trip_pressure : float, optional
        Operational safety limit representing a downstream trip setpoint [Pa].
    """
    mass_flow: float
    p_inlet: float
    p_outlet: float
    T_inlet: float
    T_outlet: float
    outlet_trip_pressure: float = None


@dataclass
class SimulationConfig:
    """
    Numerical tuning parameters for the ODE integration engine.

    Attributes
    ----------
    t_end : float
        Total physical time to simulate [s].
    rtol : float, default=1e-4
        Relative error tolerance for the adaptive step-size controller.
    atol : float, default=1e-4
        Absolute error tolerance.
    max_step : float, default=60.0
        Maximum permitted time step [s]. Limits solver aggression during
        pseudo-steady periods to ensure output fidelity.
    use_lookup_table : bool, default=True
        Flag to enable/disable fast NPZ property lookups.
    use_lru_cache : bool, default=True
        Legacy compatibility flag (no longer passed to friction factory).
    lookup_table_points : int, default=2000
        Resolution metric for property grid generation.
    method : str, default="RK45"
        SciPy `solve_ivp` integration method: `"RK45"`, `"BDF"`, or `"Radau"`.
        When `"BDF"` or `"Radau"` is chosen, `jac_sparsity` is wired automatically
        using `build_staggered_jacobian_sparsity(N)`.
    thermal_mode : str, default="pchip_instant"
        Spatial thermal closure mode:
        - `"pchip_instant"`: instantaneous PCHIP interpolation between `T_in(t)` and `T_out(t)`.
        - `"pchip_damped_buried"`: full diurnal/local station endpoints with 24h low-pass /
          synoptic interior PCHIP closure mimicking buried-pipe soil thermal damping.
    endpoint_half_volume : bool, default=True
        When True, applies staggered boundary control-volume weights
        `w = [0.5, 1.0, ..., 1.0, 0.5]` so `sum(V_i) == A * L` identically.
        Set False only for legacy full-cell volume ablation studies.
    n_nodes : int, optional
        Optional node count hint; inferred from `y0` length `(len(y0) + 1) // 2` if None.
    min_pressure_Pa : float, optional
        Optional lower pressure envelope [Pa] triggering a terminal integration event.
    """
    t_end: float
    rtol: float = 1e-4
    atol: float = 1e-4
    max_step: float = 60.0
    use_lookup_table: bool = True
    use_lru_cache: bool = True
    lookup_table_points: int = 2000
    method: str = "RK45"
    thermal_mode: str = "pchip_instant"
    endpoint_half_volume: bool = True
    n_nodes: Optional[int] = None
    min_pressure_Pa: Optional[float] = None

    def __post_init__(self) -> None:
        if self.method not in VALID_SOLVER_METHODS:
            raise ValueError(
                f"Unsupported solver method {self.method!r}. "
                f"Expected one of {VALID_SOLVER_METHODS}."
            )
        if self.thermal_mode not in VALID_THERMAL_MODES:
            raise ValueError(
                f"Unsupported thermal_mode {self.thermal_mode!r}. "
                f"Expected one of {VALID_THERMAL_MODES}."
            )


@dataclass
class BoundaryConditions:
    """
    Continuous temporal functions acting as transient boundary constraints.

    Context:
    The ODE solver demands continuous functions (not discrete tables) to evaluate
    the system state at arbitrary fractional time-steps. Accepts piecewise-linear
    interpolators, `scipy.interpolate.CubicSpline`, or arbitrary Python callables.

    Attributes
    ----------
    inlet_flow_func : Callable[[float], float]
        f(t) returning mass flow [kg/s] at the inlet (x = 0).
    outlet_flow_func : Callable[[float], float]
        f(t) returning mass flow [kg/s] at the outlet (x = L).
    Tinlet_func : Callable[[float], float]
        f(t) returning temperature [K] at the inlet (x = 0).
    Toutlet_func : Callable[[float], float]
        f(t) returning temperature [K] at the outlet (x = L).
    Tinlet_synoptic_func : Callable[[float], float], optional
        Optional 24-hour low-pass / synoptic inlet temperature [K] callable used
        to drive deep-buried interior nodes when `thermal_mode="pchip_damped_buried"`.
    Toutlet_synoptic_func : Callable[[float], float], optional
        Optional 24-hour low-pass / synoptic outlet temperature [K] callable used
        to drive deep-buried interior nodes when `thermal_mode="pchip_damped_buried"`.
    """
    inlet_flow_func: Callable[[float], float]
    outlet_flow_func: Callable[[float], float]
    Tinlet_func: Callable[[float], float]
    Toutlet_func: Callable[[float], float]
    Tinlet_synoptic_func: Optional[Callable[[float], float]] = None
    Toutlet_synoptic_func: Optional[Callable[[float], float]] = None

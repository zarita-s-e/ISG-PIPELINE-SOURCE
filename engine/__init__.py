r"""

This package contains the core numerical engine for the PipeTwin-450 pipeline 
digital twin. It provides a lumped-parameter, method-of-lines implementation
of the 1D transient compressible gas flow equations. 

Interactions:
- Accepts configuration (`configs/simulation_config.json`), boundary 
  conditions, operational limits, and geometric parameters from CLI workflows,
  benchmarks, and the `data_generation/` pipeline.
- Dispatches intensive calculations to Numba JIT-compiled kernels in 
  `transient_kernels.py`.
- Integrates with the CoolProp thermodynamic library via `PVT_lookup.py` 
  for real-gas properties.
- Solves the resulting system of ODEs using `scipy.integrate.solve_ivp`.
===============================================================================
"""

from engine.properties import *
from engine.friction import *
from engine.steady_state import *
from engine.transient_kernels import *
from engine.simulation import *
from engine.plotting import *
from engine.summary import *

from engine.PVT_lookup_multicomponent import *
from engine.geo_kc_calibration import *

from engine.data_structures import *
from engine.boundary_conditions import *
from engine.thermal_model import *

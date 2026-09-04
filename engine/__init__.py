"""
===============================================================================
       _  __ ____    _      _   _  ____  __  __ 
      | |/ /| __ )  / \    | | | ||  _ \|  \/  |
      | ' / |  _ \ / _ \   | |_| || |_) | |\/| |
      | . \ | |_) / ___ \  |  _  ||  _ <| |  | |
      |_|\_\|____/_/   \_\ |_| |_||_| \_\_|  |_|
                                                
              PIPELINE SIMULATION ENGINE        
===============================================================================

This package contains the core numerical engine for the KBA-HRM pipeline 
digital twin. It provides a lumped-parameter, method-of-lines implementation
of the 1D transient compressible gas flow equations. 

Interactions:
- Interfaces with the graphical user interface (`GUI.py`) to receive boundary 
  conditions, operational limits, and geometric parameters.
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

# ==============================================================================
# GUI MODULE INITIALIZATION
# ------------------------------------------------------------------------------
# The GUI package provides a comprehensive, interactive frontend for the KBA-HRM 
# pipeline simulation engine. This module exposes the main application window 
# and the various asynchronous worker threads to prevent UI freezing during 
# heavy numerical physics computations.
# ==============================================================================

from GUI.main_window import PipelineSimulatorGUI
from GUI.threads import (
    PVTGenerationThread, 
    PVTGenerationThreadMulti, 
    SimulationThread, 
    SteadyStateMatchingThread, 
    TransientMatchingThread
)

from scipy.optimize import minimize_scalar

import ast

def slice_methods(source_path, target_path, methods, prefix=""):
    with open(source_path, 'r') as f:
        source = f.read()
    lines = source.splitlines()
    tree = ast.parse(source)
    
    out_lines = []
    if prefix:
        out_lines.append(prefix)
        
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in methods:
            start = node.lineno - 1
            if node.decorator_list:
                start = node.decorator_list[0].lineno - 1
            out_lines.extend(lines[start:node.end_lineno])
            out_lines.append("")
            
    with open(target_path, 'w') as f:
        f.write("\n".join(out_lines))

properties_funcs = ['temperature_profile', 'load_elevation_profile', 'create_property_functions_from_npz']
friction_funcs = ['haaland_friction_factor', 'create_friction_factor_function']
steady_state_funcs = ['compute_pressure_profile_marching', 'solve_steady_state']
transient_funcs = ['compute_mass_conservation_derivatives', 'compute_momentum_derivatives', 'compute_line_pack_kernel', 'create_capacitance_function', 'create_rhs_function']
simulation_funcs = ['run_transient_simulation', 'compute_line_pack', 'compute_mass_conservation_error', 'run_pipeline_simulation']
plotting_funcs = ['_logo_path', 'add_logo_watermark', 'plot_pressure_profiles', '_convert_times_to_datetime', '_configure_datetime_axis', '_configure_datetime_index_axis', 'plot_pressure_time_series', 'plot_pressure_time_series_interactive', 'plot_pressure_time_series_interactive_mouse', 'plot_pressure_time_series_interactive_simple', 'plot_mass_flow_profiles', 'plot_temperature_profile', 'plot_density_profiles', 'plot_viscosity_profiles', 'plot_boundary_flows', 'plot_boundary_temps', 'plot_boundary_flows_and_temps', 'plot_mass_flow_heatmap', 'plot_line_pack', 'plot_mass_conservation', 'plot_pressure_heatmap', 'plot_elevation_profile', 'generate_all_plots']
summary_funcs = ['print_summary_statistics']

prefix_properties = """import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, interp1d
"""

prefix_friction = """import numpy as np
from numba import njit
"""

prefix_steady = """import numpy as np
from scipy.optimize import minimize_scalar
"""

prefix_transient = """import numpy as np
from numba import njit
"""

prefix_simulation = """import numpy as np
import time
from datetime import datetime, timedelta
from scipy.integrate import solve_ivp
from engine.utils import rmse, r_squared
"""

prefix_plotting = """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import os
"""

prefix_summary = """import numpy as np
"""

slice_methods("ISGpipelineModel.py", "Engine/properties.py", properties_funcs, prefix_properties)
slice_methods("ISGpipelineModel.py", "Engine/friction.py", friction_funcs, prefix_friction)
slice_methods("ISGpipelineModel.py", "Engine/steady_state.py", steady_state_funcs, prefix_steady)
slice_methods("ISGpipelineModel.py", "Engine/transient_kernels.py", transient_funcs, prefix_transient)
slice_methods("ISGpipelineModel.py", "Engine/simulation.py", simulation_funcs, prefix_simulation)
slice_methods("ISGpipelineModel.py", "Engine/plotting.py", plotting_funcs, prefix_plotting)
slice_methods("ISGpipelineModel.py", "Engine/summary.py", summary_funcs, prefix_summary)


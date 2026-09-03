import ast
import builtins

def get_undefined_names(filename):
    with open(filename, 'r') as f:
        tree = ast.parse(f.read())
    
    defined = set(dir(builtins))
    # Add some common things that might be in * imports
    defined.update(['np', 'pd', 'plt', 'Callable', 'Dict', 'Any', 'List', 'Optional', 'Tuple', 'Path', 'DataFilesConfig', 'PipelineConfig', 'FluidConfig', 'BoundaryConditions', 'SimulationConfig'])
    defined.update(['load_elevation_profile', 'temperature_profile', 'create_property_functions_from_npz', 'haaland_friction_factor', 'create_friction_factor_function', 'compute_pressure_profile_marching', 'solve_steady_state', 'compute_mass_conservation_derivatives', 'compute_momentum_derivatives', 'compute_line_pack_kernel', 'create_capacitance_function', 'create_rhs_function', 'run_transient_simulation', 'compute_line_pack', 'compute_mass_conservation_error', 'run_pipeline_simulation'])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names: defined.add(n.asname or n.name)
        elif isinstance(node, ast.ImportFrom):
            for n in node.names: defined.add(n.asname or n.name)
        elif isinstance(node, ast.FunctionDef):
            defined.add(node.name)
            for arg in node.args.args: defined.add(arg.arg)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name): defined.add(t.id)

    undefined = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in defined:
                undefined.add(node.id)
                
    return undefined

import glob
for f in glob.glob('Engine/*.py'):
    undef = get_undefined_names(f)
    if undef:
        print(f"{f}: {undef}")

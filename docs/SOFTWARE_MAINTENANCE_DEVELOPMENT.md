# KBA-HRM Pipeline Simulator - Software Maintenance & Development Documentation

**Version:** 1.0  
**Date:** November 2025  
**Author:** ISG HRM TECH-PUITS ZARITA Salah Eddine

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Codebase Structure](#codebase-structure)
3. [Module Documentation](#module-documentation)
4. [Development Guidelines](#development-guidelines)
5. [Testing Strategy](#testing-strategy)
6. [Maintenance Procedures](#maintenance-procedures)
7. [Deployment](#deployment)
8. [Troubleshooting](#troubleshooting)
9. [Future Enhancements](#future-enhancements)

---

## Architecture Overview

### System Architecture

```
┌──────────────────────────────────────────────────┐
│          USER INTERFACE (GUI.py)                  │
│  Input Controls | Configuration | Visualization  │
└────────────────────┬─────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────┐
│    SIMULATION ENGINE (ISGpipelineModel.py)       │
│  Steady-State | Transient | Properties | Models  │
└────────────────────┬─────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────┐
│    PROPERTY COMPUTATION (PVT_lookup.py)          │
│  CoolProp Interface | Grid Generation | Interp   │
└────────────────────┬─────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────┐
│     DATA MANAGEMENT (CSV/NPZ files)              │
│  Elevation Profiles | PVT Tables | Config Files  │
└──────────────────────────────────────────────────┘
```

### Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Language | Python 3.9+ | Core development |
| Numerical | NumPy, SciPy | Arrays, ODE solving |
| Thermophysics | CoolProp | Gas properties |
| Performance | Numba | JIT compilation |
| Visualization | Matplotlib, Plotly | Plotting |
| GUI | PyQt6 | Desktop interface |
| Data | Pandas | CSV handling |

---

## Codebase Structure

### File Organization

```
KBA-HRM Pipeline Simulator/
│
├── Core Modules
│   ├── ISGpipelineModel.py          # Simulation engine (3346 lines)
│   ├── GUI.py                        # User interface (3397 lines)
│   ├── PVT_lookup.py                 # PVT generator (657 lines)
│   ├── PVT_lookup_multicomponent.py  # Multi-comp PVT (633 lines)
│   └── alignment.py                  # 3D visualization (300 lines)
│
├── Data Files
│   ├── temperature_shape_model.pkl   # PCHIP temperature model
│   ├── pipeline_data.csv             # Configuration data
│   └── BV_x_z.csv                    # Block valve locations
│
├── Elevation Survey/                 # Elevation profiles & docs
├── lookup_tables/                    # PVT tables & plots
├── __pycache__/                      # Compiled cache
│
└── Documentation
    ├── requirements.txt
    ├── GENERAL_DOCUMENTATION.md
    ├── ENGINEERING_DOCUMENTATION.md
    └── SOFTWARE_MAINTENANCE_DEVELOPMENT.md
```

### Code Metrics

| File | Lines | Complexity | Key Functions |
|------|-------|------------|---------------|
| ISGpipelineModel.py | 3346 | High | 50+ functions |
| GUI.py | 3397 | High | 80+ methods |
| PVT_lookup.py | 657 | Medium | 15 methods |
| PVT_lookup_multicomponent.py | 633 | Medium | 12 methods |
| alignment.py | 300 | Low | 3 functions |

---

## Module Documentation

### ISGpipelineModel.py - Core Simulation Engine

**Key Sections**:

1. **Configuration Classes** (Lines 173-444):
   - `DataFilesConfig`: File paths
   - `PipelineConfig`: Geometry and discretization
   - `FluidConfig`: Gas properties
   - `OperatingConditions`: Steady-state point
   - `SimulationConfig`: Solver settings
   - `BoundaryConditions`: Time-dependent BCs

2. **Boundary Condition Builders** (Lines 452-726):
   - `create_step_boundary_condition()`: Flow schedules
   - `create_temperature_boundary_condition()`: Temperature schedules
   - `create_boundary_conditions_from_schedule()`: Factory function

3. **Gas Properties** (Lines 795-902):
   - `create_property_functions_from_npz()`: Load PVT tables
   - Vectorized density, viscosity, compressibility functions

4. **Friction Model** (Lines 910-1077):
   - `haaland_friction_factor()`: Numba-optimized calculation
   - `create_friction_factor_function()`: Friction function factory

5. **Numba Kernels** (Lines 1085-1505):
   - `compute_mass_conservation_derivatives()`: dP/dt
   - `compute_momentum_derivatives()`: dṁ/dt
   - `compute_line_pack_kernel()`: Parallel computation

6. **Steady-State Solver** (Lines 1512-1700):
   - Robust bracketing with fallback optimization
   - Fixed-point iteration for property consistency

7. **Transient Solver** (Lines 1700+):
   - `run_pipeline_simulation()`: Main entry point
   - ODE system assembly and integration
   - Result post-processing and visualization

### GUI.py - User Interface

**Architecture**:

1. **Worker Threads** (Lines 66-375):
   - `PVTGenerationThread`: Background PVT generation
   - `PVTGenerationThreadMulti`: Multi-component PVT
   - `SimulationThread`: Asynchronous simulation

2. **Main Window** (Lines 687+):
   - Tabbed interface for configuration
   - Dynamic tables with add/remove rows
   - Real-time validation and error checking

3. **Tabs**:
   - **Pipeline**: Geometry, elevation profile
   - **Fluid**: Gas composition, PVT tables
   - **Operating**: Pressures, temperatures
   - **Simulation**: Time settings, tolerances
   - **Boundaries**: Flow schedules with date/time
   - **Results**: Visualization and export

### PVT_lookup.py - Property Table Generator

**Core Class**: `GasPropertyTableGenerator`

**Key Methods**:
- `fill_property_grids()`: Compute properties at all (P,T) points
- `handle_invalid_points()`: Interpolate NaN values
- `validate_table()`: Quality checks
- `save_lookup_table()`: Write NPZ with metadata
- `plot_property_surfaces_plotly()`: 3D plots
- `plot_property_contours_plotly()`: 2D contours

### PVT_lookup_multicomponent.py

**Enhancements over Single-Component**:
- HEOS backend for mixtures
- Composition handling and normalization
- Parallel computation via multiprocessing
- Faster for large grids (50×50 to 100×100)

### alignment.py - Pipeline Visualization

**Purpose**: 3D visualization of pipeline route

**Functions**:
- `calculate_pipeline_coordinates()`: Convert survey data to 3D coords
- `get_coords_at_chainage()`: Interpolate positions
- Plotly 3D plot with facilities and block valves

---

## Development Guidelines

### Code Style

**PEP 8 Compliance**:
- 4 spaces indentation
- Max line length: 100-120 characters
- Descriptive variable names
- Docstrings for all public functions

**Example Function**:
```python
def compute_line_pack(
    p_solution: np.ndarray,
    rho_func: Callable,
    V_node: float
) -> np.ndarray:
    """
    Compute total pipeline inventory.
    
    Args:
        p_solution: Pressure at nodes [N × T] [Pa]
        rho_func: Density function ρ(P,T)
        V_node: Control volume [m³]
    
    Returns:
        pack: Line pack at each time [T] [kg]
    """
    # Implementation
```

### Documentation Standards

**Module Headers**:
```python
"""
==================================================================================
MODULE NAME
==================================================================================
Brief description.

AUTHOR: Name
DATE: Month Year
==================================================================================
"""
```

**Inline Comments**:
- Explain **why**, not **what**
- Document assumptions
- Reference equations/theory

### Version Control

**Git Workflow**:
- `main`: Stable production
- `develop`: Integration branch
- `feature/*`: New features
- `bugfix/*`: Bug fixes

**Commit Format**:
```
[Type] Brief summary (50 chars)

Detailed explanation.
- Why the change
- What it affects
```

Types: `feat`, `fix`, `docs`, `refactor`, `test`

---

## Testing Strategy

### Unit Tests

```python
def test_friction_factor():
    """Test Haaland friction calculation."""
    # Laminar regime
    Re = 1000
    f = haaland_friction_factor(Re, 0.0001)
    assert np.isclose(f, 64/Re)
    
    # Turbulent regime
    Re = 1e6
    f = haaland_friction_factor(Re, 0.0001)
    assert 0.01 < f < 0.05
```

### Integration Tests

```python
def test_steady_state():
    """Test steady-state solver."""
    pipeline = PipelineConfig(...)
    p_profile = solve_steady_state(...)
    
    # Pressure decreases
    assert np.all(np.diff(p_profile) < 0)
    
    # Outlet matches target
    assert np.isclose(p_profile[-1], p_target, rtol=1e-3)
```

### Performance Tests

```python
def test_simulation_speed():
    """Ensure simulation completes in time."""
    start = time.time()
    results = run_pipeline_simulation(...)
    elapsed = time.time() - start
    assert elapsed < 60, f"Too slow: {elapsed:.1f}s"
```

---

## Maintenance Procedures

### Routine Maintenance

**Weekly**:
- Monitor logs for errors
- Check disk space
- Verify GUI responsiveness

**Monthly**:
- Update dependencies (security patches)
- Clear __pycache__ if needed
- Backup data files

**Quarterly**:
- Code review
- Performance profiling
- Documentation updates

### Dependency Management

**Update Procedure**:
```bash
# Check versions
pip list | grep -E 'numpy|scipy|numba'

# Update safely (test after each)
pip install --upgrade numpy scipy

# Update requirements.txt
pip freeze > requirements.txt
```

**Compatibility Matrix**:
| Package | Min | Tested | Notes |
|---------|-----|--------|-------|
| Python | 3.9 | 3.11 | 3.12 OK |
| NumPy | 1.20 | 1.24 | Stable |
| SciPy | 1.7 | 1.11 | Stable |
| Numba | 0.56 | 0.58 | JIT |
| CoolProp | 6.4.1 | 6.6 | HEOS |
| PyQt6 | 6.2 | 6.5 | GUI |

### Bug Tracking

**Priority Levels**:
- **Critical**: Crashes, data loss
- **High**: Wrong results, broken features
- **Medium**: Minor bugs, usability
- **Low**: Cosmetic issues

---

## Deployment

### Distribution Options

**1. Python Package**:
```bash
python setup.py bdist_wheel
pip install dist/KBA_HRM_Simulator-1.0.0-py3-none-any.whl
```

**2. Standalone Executable**:
```bash
pip install pyinstaller
pyinstaller --onefile --windowed GUI.py
```

**3. Docker Container**:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "GUI.py"]
```

### Installation

**End Users**:
1. Install Python 3.9+
2. Extract package
3. `pip install -r requirements.txt`
4. `python GUI.py`

**Developers**:
1. Clone repository
2. `python -m venv venv && source venv/bin/activate`
3. `pip install -e .`
4. `pip install pytest black flake8`

---

## Troubleshooting

### Common Issues

**1. Numba Compilation Errors**:
- Ensure type consistency (int vs float)
- Use explicit type annotations
- Check Numba supported operations

**2. CoolProp Failures**:
- Verify P, T within valid range
- Check fluid name spelling
- Normalize composition to sum=1.0

**3. Memory Leaks**:
- Clear large arrays after use
- Close Matplotlib figures
- Use `del` and `gc.collect()`

**4. GUI Freezing**:
- Run simulation in separate thread
- Emit progress signals
- Implement cancellation

### Performance Issues

**Slow Simulation**:
- Reduce number of nodes (start with 50-100)
- Increase max time step
- Enable all optimizations
- Check Numba installation

**Memory Usage**:
- Monitor with `memory_profiler`
- Reduce PVT table resolution
- Use generators for large data

---

## Future Enhancements

### Planned Features

1. **Real-Time Integration**:
   - SCADA connection
   - Live monitoring
   - Auto-calibration

2. **Advanced Thermal**:
   - Energy equation
   - Joule-Thomson effects
   - Soil properties

3. **Leak Detection**:
   - Pressure wave analysis
   - Mass balance
   - Alerts

4. **Optimization**:
   - Flow optimization
   - Compressor scheduling
   - Energy minimization

5. **Machine Learning**:
   - Predictive maintenance
   - Anomaly detection
   - Demand forecast

### Technical Debt

**Refactoring**:
- Split ISGpipelineModel.py into modules
- Enhanced error handling
- Configuration validation
- Performance profiling

---

## API Reference

### Core Functions

```python
# Main simulation entry point
results = run_pipeline_simulation(
    pipeline_config,
    fluid_config,
    operating_conditions,
    simulation_config,
    data_files_config,
    verbose=True
)

# Returns:
# - 't_history': Time array [s]
# - 'p_solution': Pressure [N × T] [Pa]
# - 'm_solution': Mass flow [N-1 × T] [kg/s]
# - 'T_solution': Temperature [N × T] [K]
# - 'linepack': Total mass [T] [kg]
# - 'steady_state': Initial solution
# - 'config': Configuration objects
```

### Property Generation

```python
from PVT_lookup import GasPropertyTableGenerator, LookupTableConfig

config = LookupTableConfig(
    fluid_name="Methane",
    p_min=40e5, p_max=80e5,
    T_min=280, T_max=330,
    nP=100, nT=100,
    output_dir="./lookup_tables"
)

generator = GasPropertyTableGenerator(config)
generator.fill_property_grids()
generator.handle_invalid_points()
generator.validate_table()
generator.save_lookup_table()
```

---

**Document Version:** 1.0  
**Last Updated:** November 2025  
**Contact:** ISG HRM TECH-PUITS ZARITA Salah Eddine

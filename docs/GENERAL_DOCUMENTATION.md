# KBA-HRM Pipeline Simulator - General Documentation

**Version:** 1.0  
**Date:** November 2025  
**Author:** ISG HRM TECH-PUITS ZARITA Salah Eddine  
**Organization:** In Salah Gas (ISG)

---

## Table of Contents

1. [Overview](#overview)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Getting Started](#getting-started)
5. [Features](#features)
6. [User Interface Guide](#user-interface-guide)
7. [Workflow](#workflow)
8. [Input Data Requirements](#input-data-requirements)
9. [Output and Results](#output-and-results)
10. [Troubleshooting](#troubleshooting)
11. [Best Practices](#best-practices)
12. [Glossary](#glossary)

---

## Overview

### Purpose

The **KBA-HRM Pipeline Simulator** is a comprehensive transient flow simulation tool designed for modeling natural gas flow in high-pressure transmission pipelines. It simulates the time-dependent behavior of gas pressure, flow rate, and line pack in response to operational changes such as flow rate adjustments, pressure variations, and temperature fluctuations.

### Application Domain

This simulator is specifically designed for the **KBA CPF to HRM CPF pipeline** at In Salah Gas, Algeria, but can be adapted for any natural gas transmission pipeline system.

### Key Capabilities

- **Transient Flow Simulation**: Models dynamic pressure and flow rate changes over time
- **Non-Isothermal Analysis**: Accounts for temperature variations along the pipeline
- **Real Terrain Modeling**: Incorporates actual elevation profiles from survey data
- **Multi-Component Gas**: Supports complex natural gas mixtures
- **High-Performance Computing**: Utilizes Numba JIT compilation for fast execution
- **Interactive GUI**: User-friendly interface for configuration and visualization
- **Comprehensive Visualization**: 2D/3D plots, time series, and interactive dashboards

---

## System Requirements

### Hardware Requirements

- **Processor**: Multi-core CPU (Intel i5/i7 or AMD equivalent) recommended
- **RAM**: Minimum 8 GB, 16 GB recommended for large simulations
- **Storage**: 2 GB free disk space for software and data files
- **Display**: 1920×1080 resolution or higher recommended

### Software Requirements

- **Operating System**: Linux (primary), Windows 10/11, or macOS 10.15+
- **Python**: Version 3.9 or higher
- **Python Libraries** (see `requirements.txt`):
  - NumPy ≥ 1.20.0
  - SciPy ≥ 1.7.0
  - Pandas ≥ 1.3.0
  - CoolProp ≥ 6.4.1
  - Numba ≥ 0.56.0
  - Matplotlib ≥ 3.4.0
  - Seaborn ≥ 0.11.0
  - Plotly ≥ 5.0.0
  - PyQt6 ≥ 6.2.0

---

## Installation

### Step 1: Install Python

Ensure Python 3.9+ is installed on your system. Verify installation:

```bash
python --version
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv pipeline_env
source pipeline_env/bin/activate  # On Linux/macOS
# OR
pipeline_env\Scripts\activate  # On Windows
```

### Step 3: Install Dependencies

Navigate to the simulator directory and install required packages:

```bash
cd "ISG Pipeline/KBA-HRM Pipeline Simulator"
pip install -r requirements.txt
```

### Step 4: Verify Installation

Test the installation by launching the GUI:

```bash
python GUI.py
```

---

## Getting Started

### Quick Start Guide

1. **Launch the Application**
   ```bash
   python GUI.py
   ```

2. **Load Required Data Files**
   - **PVT Lookup Table**: Load pre-computed gas properties (`.npz` file)
   - **Elevation Profile**: Load terrain data (`.csv` file with `x` and `z` columns)

3. **Configure Pipeline Parameters**
   - Navigate to the **Pipeline** tab
   - Set diameter, roughness, and number of nodes

4. **Set Operating Conditions**
   - Navigate to the **Operating** tab
   - Define inlet/outlet pressures and temperatures
   - Set initial mass flow rate

5. **Configure Simulation Settings**
   - Navigate to the **Simulation** tab
   - Set start/end times and solver tolerances

6. **Define Boundary Conditions**
   - Navigate to the **Boundaries** tab
   - Set inlet/outlet flow schedules

7. **Run Simulation**
   - Click **▶ Run Simulation**
   - Monitor progress in the output panel

8. **View Results**
   - Navigate to the **Results** tab
   - Explore pressure profiles, flow rates, and line pack

---

## Features

### Core Simulation Capabilities

#### 1. **Transient Flow Modeling**
   - Solves mass and momentum conservation equations
   - Method of lines discretization with staggered grid
   - Adaptive ODE solver (RK45) for time integration

#### 2. **Non-Isothermal Modeling**
   - Data-driven temperature profiles using PCHIP interpolation
   - Accounts for boundary layer effects and soil thermal properties
   - Time-dependent inlet/outlet temperatures

#### 3. **Real Gas Properties**
   - CoolProp integration for accurate thermophysical properties
   - Support for multi-component natural gas mixtures
   - Pre-computed lookup tables for performance

#### 4. **Terrain Modeling**
   - Variable elevation profiles from survey data
   - Gravity effects on pressure distribution
   - 3D visualization of pipeline alignment

#### 5. **Performance Optimization**
   - Numba JIT compilation (2-10× speedup)
   - Parallel computation for line pack calculations
   - Vectorized property evaluations

### User Interface Features

#### 1. **Tabbed Configuration Interface**
   - Pipeline: Physical properties and elevation
   - Fluid: Gas composition and PVT data
   - Operating: Steady-state conditions
   - Simulation: Time settings and tolerances
   - Boundaries: Dynamic flow schedules
   - Results: Visualization and analysis

#### 2. **PVT Table Generation**
   - Single-component and multi-component gas support
   - Automatic property computation over P-T ranges
   - 3D surface plots and contour visualizations
   - Progress monitoring with status updates

#### 3. **Interactive Boundary Conditions**
   - Date/time-based scheduling
   - Multiplier or absolute value modes
   - Visual table editing with add/remove/clear

#### 4. **Comprehensive Visualization**
   - Pressure and flow rate time series
   - Spatial profiles at selected times
   - Line pack evolution
   - Interactive Plotly charts
   - Export to HTML

---

## User Interface Guide

### Main Window Layout

```
┌─────────────────────────────────────────────────────────────┐
│  Title Bar: ISG KBA-HRM Pipeline Simulation         [Logo]  │
├──────────────────┬──────────────────────────────────────────┤
│  Input Panel     │  Output Panel                            │
│  (Left 60%)      │  (Right 40%)                             │
│                  │                                          │
│  [Tabs:]         │  [Log Output]                            │
│  • Pipeline      │  • Console messages                      │
│  • Fluid         │  • Progress updates                      │
│  • Operating     │  • Warnings/Errors                       │
│  • Simulation    │                                          │
│  • Boundaries    │                                          │
│  • Results       │                                          │
│                  │                                          │
│  [Buttons:]      │                                          │
│  ▶ Run           │                                          │
│  🔄 Reset        │                                          │
│  📥 Import       │                                          │
│  💾 Export       │                                          │
└──────────────────┴──────────────────────────────────────────┘
```

### Tab Descriptions

#### **Pipeline Tab**
- **Diameter**: Internal pipe diameter (m)
- **Roughness**: Absolute wall roughness (mm)
- **Number of Nodes**: Spatial discretization points
- **Elevation Profile**: Load from CSV or enter manually

#### **Fluid Tab**
- **PVT Lookup**: Load pre-computed gas properties
- **Gas Composition**: Define mole fractions for mixture
- **Generate PVT Tables**: Create new lookup tables

#### **Operating Tab**
- **Mass Flow**: Initial steady-state flow rate (kg/s)
- **Inlet Pressure**: Upstream boundary pressure (barg)
- **Outlet Pressure**: Downstream boundary pressure (barg)
- **Temperatures**: Inlet/outlet temperatures (°C)

#### **Simulation Tab**
- **Start/End Date/Time**: Simulation time window
- **Max Time Step**: ODE solver maximum step (s)
- **Tolerances**: Relative and absolute tolerances
- **Optimizations**: Enable caching and parallel computation

#### **Boundaries Tab**
- **Mode Selection**: Auto, Multiplier, or Absolute
- **Inlet Schedule**: Time-dependent inlet flow rates
- **Outlet Schedule**: Time-dependent outlet flow rates
- **Transition Time**: Duration of flow rate changes

#### **Results Tab**
- **Visualization Options**: Select plot types
- **Time Slider**: Choose specific time for spatial profiles
- **Export**: Save plots to HTML files
- **View HTML Plots**: Open generated visualizations

---

## Workflow

### Typical Simulation Workflow

```mermaid
graph TD
    A[Start] --> B[Prepare Input Data]
    B --> C[Generate PVT Table]
    C --> D[Load Elevation Profile]
    D --> E[Configure Pipeline]
    E --> F[Set Operating Conditions]
    F --> G[Define Boundary Conditions]
    G --> H[Run Simulation]
    H --> I[Analyze Results]
    I --> J{Satisfactory?}
    J -->|No| K[Adjust Parameters]
    K --> H
    J -->|Yes| L[Export Results]
    L --> M[End]
```

### Step-by-Step Process

1. **Data Preparation**
   - Collect pipeline survey data (elevation profile)
   - Obtain gas composition analysis
   - Gather operational data (pressures, temperatures, flow rates)

2. **PVT Table Generation**
   - Define pressure and temperature ranges
   - Set grid resolution (typically 50×50 to 100×100)
   - Generate NPZ file and validation plots

3. **Pipeline Configuration**
   - Input geometric parameters
   - Load elevation CSV file
   - Verify spatial discretization

4. **Operating Point Setup**
   - Define steady-state conditions
   - Set boundary pressures and temperatures
   - Provide initial mass flow estimate

5. **Boundary Condition Definition**
   - Create time-based flow schedules
   - Define inlet/outlet variations
   - Set transition times

6. **Simulation Execution**
   - Click Run Simulation
   - Monitor progress and logs
   - Wait for completion (typically 10-60 seconds)

7. **Results Analysis**
   - Review pressure and flow profiles
   - Examine line pack variations
   - Check for anomalies or instabilities

8. **Documentation and Export**
   - Export plots to HTML
   - Save configuration for future reference
   - Document findings and recommendations

---

## Input Data Requirements

### Essential Input Files

#### 1. **PVT Lookup Table (`.npz` file)**

**Purpose**: Pre-computed gas thermophysical properties

**Contents**:
- Pressure grid (Pa)
- Temperature grid (K)
- Density grid (kg/m³)
- Viscosity grid (Pa·s)
- Compressibility derivative (kg/m³/Pa)
- Metadata (JSON)

**Generation**: Use `PVT_lookup.py` or GUI PVT generator

**Example**:
```
gas_properties_methane_96.4pct_nitrogen_2.2pct_ethane_1.2pct_table.npz
```

#### 2. **Elevation Profile (`.csv` file)**

**Purpose**: Pipeline terrain elevation data

**Format**:
```csv
x,z
0.0,285.0
1000.0,286.5
2000.0,288.0
...
```

**Requirements**:
- Must contain `x` (distance, m) and `z` (elevation, m) columns
- Must cover entire pipeline length
- Sorted by increasing distance

**Example**:
```
BV_x_z.csv
```

### Optional Input Files

#### 3. **Configuration File (`.json`)**

**Purpose**: Save/load complete simulation setup

**Contents**:
- All parameter values
- Boundary condition schedules
- File paths
- Simulation settings

**Usage**: Import/Export via GUI buttons

### Parameter Value Ranges

| Parameter | Typical Range | Units | Notes |
|-----------|---------------|-------|-------|
| Diameter | 0.3 - 1.5 | m | 12" - 60" pipes |
| Roughness | 0.001 - 0.1 | mm | Commercial steel: 0.045 mm |
| Inlet Pressure | 40 - 100 | barg | Typical transmission |
| Outlet Pressure | 30 - 90 | barg | Must be < inlet |
| Temperature | -20 - 60 | °C | Ambient to heated |
| Mass Flow | 50 - 500 | kg/s | Pipeline capacity dependent |
| Nodes | 20 - 500 | - | Balance accuracy vs speed |

---

## Output and Results

### Generated Files and Plots

#### 1. **Simulation Results**

**Pressure Profiles**:
- Time series at inlet, midpoint, outlet
- Spatial profiles at selected times
- Contour plots (distance vs time)

**Flow Rates**:
- Inlet and outlet mass flow rates
- Flow distribution along pipeline
- Flow rate transients

**Line Pack**:
- Total mass inventory over time
- Pack accumulation/depletion rates
- Comparison with steady state

#### 2. **PVT Visualization**

**3D Surface Plots** (HTML, interactive):
- Density vs (P, T)
- Viscosity vs (P, T)
- Compressibility factor vs (P, T)
- Density derivative vs (P, T)

**Contour Plots** (HTML, interactive):
- 2D contours of all properties
- Iso-lines with labels
- Operating point markers

#### 3. **Exported Data**

**HTML Files**:
- Self-contained interactive plots
- Viewable in any web browser
- Embedded Plotly charts

**CSV Files** (optional):
- Time series data
- Spatial profiles
- For external analysis (Excel, MATLAB, etc.)

### Interpreting Results

#### Pressure Analysis

**Normal Behavior**:
- Smooth pressure decline from inlet to outlet
- Gradual changes during transients
- Stabilization to new steady state

**Warning Signs**:
- Steep pressure drops (choking risk)
- Oscillations (numerical instability)
- Negative pressures (unphysical)

#### Flow Rate Analysis

**Normal Behavior**:
- Conservation of mass (inlet ≈ outlet at steady state)
- Smooth transitions during changes
- Consistent with boundary conditions

**Warning Signs**:
- Large inlet/outlet differences (line pack changes)
- Sudden flow reversals
- Unrealistic flow magnitudes

#### Line Pack Analysis

**Normal Behavior**:
- Gradual increase/decrease during transients
- Stabilizes when flow balance restored
- Within pipeline capacity limits

**Warning Signs**:
- Excessive pack accumulation (overpressure risk)
- Rapid pack depletion (supply interruption)
- Oscillatory behavior

---

## Troubleshooting

### Common Issues and Solutions

#### Issue 1: Simulation Fails to Start

**Symptoms**: Error message on clicking "Run Simulation"

**Possible Causes**:
- Missing PVT lookup file
- Missing elevation profile
- Invalid parameter values

**Solutions**:
- Verify all required files are loaded
- Check file paths in error message
- Validate parameter ranges
- Review console output for specific errors

#### Issue 2: Steady-State Solver Fails

**Symptoms**: "Steady-state root not found" error

**Possible Causes**:
- Inconsistent boundary conditions
- Insufficient pressure differential
- Unrealistic mass flow guess

**Solutions**:
- Increase pressure difference (inlet - outlet)
- Adjust initial mass flow estimate
- Check elevation profile for errors
- Verify PVT data covers operating range

#### Issue 3: Simulation is Very Slow

**Symptoms**: Long computation time (> 5 minutes)

**Possible Causes**:
- Too many nodes
- Small time steps
- Large simulation duration

**Solutions**:
- Reduce number of nodes (start with 50-100)
- Increase max time step
- Enable all optimizations (cache, parallel)
- Ensure Numba is properly installed

#### Issue 4: Unphysical Results

**Symptoms**: Negative pressures, extreme values, oscillations

**Possible Causes**:
- Numerical instability
- Incorrect boundary conditions
- Bad initial conditions

**Solutions**:
- Decrease solver tolerances
- Reduce max time step
- Check boundary condition schedules
- Verify steady-state solution

#### Issue 5: PVT Generation Fails

**Symptoms**: Error during table generation

**Possible Causes**:
- Invalid pressure/temperature range
- Gas composition sums > 1.0
- CoolProp backend issues

**Solutions**:
- Normalize composition to sum = 1.0
- Ensure P/T range is physical (above critical point)
- Check CoolProp installation
- Use single-component as test case

---

## Best Practices

### Simulation Setup

1. **Start Simple**
   - Begin with constant boundary conditions
   - Use coarse spatial discretization (50-100 nodes)
   - Run short simulations (1-2 hours)
   - Verify steady-state solution

2. **Progressive Refinement**
   - Increase spatial resolution gradually
   - Add boundary condition complexity
   - Extend simulation duration
   - Monitor computational cost

3. **Validate Results**
   - Compare with field data if available
   - Check mass balance (inlet - outlet = Δline pack)
   - Verify physical plausibility
   - Perform sensitivity analysis

### Data Management

1. **File Organization**
   - Keep all input files in project directory
   - Use descriptive file names with dates
   - Maintain backup copies
   - Document data sources

2. **Version Control**
   - Save configuration files after successful runs
   - Track parameter changes
   - Document modifications
   - Archive important results

3. **Quality Assurance**
   - Verify input data accuracy
   - Cross-check with independent sources
   - Validate assumptions
   - Document limitations

### Performance Optimization

1. **Spatial Discretization**
   - Rule of thumb: dx < 1 km
   - Minimum: 20-30 nodes
   - Typical: 80-100 nodes
   - Maximum: 500 nodes (diminishing returns)

2. **Time Integration**
   - Max time step: 60-300 seconds
   - Tolerances: rtol = atol = 1e-5 (balanced)
   - Tighter for accuracy: 1e-6
   - Looser for speed: 1e-4

3. **Computational Efficiency**
   - Use pre-computed PVT tables (10-100× faster)
   - Enable LRU cache
   - Utilize parallel computation
   - Close unnecessary applications during simulation

---

## Glossary

### Technical Terms

**Boundary Conditions**: Specified values at pipeline ends (inlet/outlet) that drive the simulation

**Compressibility Factor (Z)**: Deviation from ideal gas behavior, Z = PV/(nRT)

**Darcy Friction Factor**: Dimensionless parameter quantifying pipe wall resistance

**Line Pack**: Total mass of gas contained in the pipeline

**Method of Lines**: Numerical technique discretizing space while keeping time continuous

**Non-Isothermal**: Temperature varies along the pipeline

**Numba JIT**: Just-in-time compiler accelerating Python code to machine code

**ODE Solver**: Algorithm for integrating ordinary differential equations over time

**PCHIP**: Piecewise Cubic Hermite Interpolating Polynomial

**PVT Properties**: Pressure-Volume-Temperature relationships

**Reynolds Number**: Ratio of inertial to viscous forces, Re = ρvD/μ

**Staggered Grid**: Pressure at nodes, flow rate at segment centers

**Transient Flow**: Time-dependent flow behavior

### Acronyms

- **CPF**: Central Processing Facility
- **CSV**: Comma-Separated Values
- **GUI**: Graphical User Interface
- **HRM**: Hassi R'Mel
- **ISG**: In Salah Gas
- **JIT**: Just-In-Time (compilation)
- **KBA**: Krechba
- **NPZ**: NumPy Zipped archive
- **ODE**: Ordinary Differential Equation
- **PVT**: Pressure-Volume-Temperature

### Units

| Quantity | Unit | Symbol | Conversion |
|----------|------|--------|------------|
| Pressure | Pascal | Pa | 1 bar = 100,000 Pa |
| Pressure | Bar (gauge) | barg | Absolute = gauge + 1.01325 bar |
| Temperature | Kelvin | K | K = °C + 273.15 |
| Temperature | Celsius | °C | °C = K - 273.15 |
| Mass Flow | Kilogram per second | kg/s | 1 kg/s = 3600 kg/h |
| Distance | Meter | m | 1 km = 1000 m |
| Diameter | Meter | m | 1 inch = 0.0254 m |
| Roughness | Millimeter | mm | 1 mm = 0.001 m |
| Density | Kilogram per cubic meter | kg/m³ | - |
| Viscosity | Pascal-second | Pa·s | 1 Pa·s = 1000 cP |

---

## Contact and Support

### Technical Support

For technical questions, bug reports, or feature requests, please contact:

**ISG HRM TECH-PUITS**  
**Engineer:** ZARITA Salah Eddine  
**Location:** In Salah Gas, Algeria  
**Date:** November 2025

### Additional Resources

- **Code Repository**: Internal ISG repository
- **Documentation**: This file and companion engineering/maintenance docs
- **Training Materials**: Contact engineering team for training sessions

---

**Document Version:** 1.0  
**Last Updated:** November 2025  
**Next Review:** Annually or upon major updates

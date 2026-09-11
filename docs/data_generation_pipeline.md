# KBA-HRM Synthetic Data Generation Pipeline — Complete Technical Reference

> [!NOTE]
> This document provides an exhaustive, step-by-step breakdown of how synthetic pipeline simulation data is generated, validated, filtered, serialized, and prepared for machine learning training in the KBA-HRM pipeline project. Every module, function, threshold, and decision point is documented.


### 17.4 Scenario Configurator Dashboard

**File:** [`scenario_configurator.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/scenario_configurator.py)

An interactive Streamlit application that allows dynamic adjustment of global parameters, event probabilities, and the simulation operating envelope.
Features:
- Instantaneous boundary condition preview without running the full PDE simulation.
- Modifies `events.yaml`, `envelope.yaml`, and `simulation_config.json` directly.
- Renders stochastic processes (like the Finite State Machine event) accurately with 1-minute temporal resolution.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Configuration System](#2-configuration-system)
3. [Pipeline Execution Flow](#3-pipeline-execution-flow)
4. [Step 1 — CLI Entry & Bootstrap](#step-1--cli-entry--bootstrap)
5. [Step 2 — Configuration Loading & Validation](#step-2--configuration-loading--validation)
6. [Step 3 — Scenario Sampling](#step-3--scenario-sampling)
7. [Step 4 — Operating Point Sampling (Distributions)](#step-4--operating-point-sampling-distributions)
8. [Step 5 — Pre-Event History Generation](#step-5--pre-event-history-generation)
9. [Step 6 — Transient Event Generation](#step-6--transient-event-generation)
10. [Step 7 — Scenario Assembly](#step-7--scenario-assembly)
11. [Step 8 — Simulation Execution (Runner)](#step-8--simulation-execution-runner)
12. [Step 9 — Physics Engine Execution](#step-9--physics-engine-execution)
13. [Step 10 — Post-Simulation Validation (16 Checks)](#step-10--post-simulation-validation-16-checks)
14. [Step 11 — Data Serialization](#step-11--data-serialization)
15. [Step 12 — Manifest Management](#step-12--manifest-management)
16. [Step 13 — Parallel Orchestration](#step-13--parallel-orchestration)
17. [Phase 2: Step 14 — ML Split Assignment & Routing](#phase-2-step-14--ml-split-assignment--routing)
18. [Phase 2: Step 15 — Normalization & Derived Labels](#phase-2-step-15--normalization--derived-labels)
19. [Phase 2: Step 16 — ML Window Extraction](#phase-2-step-16--ml-window-extraction)
20. [Step 17 — Quality Assurance Analysis](#step-17--quality-assurance-analysis)
21. [Step 18 — Report Generation & Dashboard](#step-18--report-generation--dashboard)
22. [Output Directory Structure](#output-directory-structure)
23. [Module Reference Map](#module-reference-map)
24. [Complete Validation Thresholds Reference](#complete-validation-thresholds-reference)

---

## 1. Architecture Overview

The data generation pipeline creates **synthetic transient pipeline simulation data** for training ML surrogate models (LSTMs, PINNs, Transformers) that predict KBA (Knowledge-Based Analysis) pressure drops and HRM (High Rate Monitoring) trip events on the In Salah Gas pipeline network.

```mermaid
flowchart TD
    subgraph Phase 1: Simulation Generation
    A["CLI: generate<br/>(cli.py)"] --> B["Config Load<br/>(simulation.yaml)"]
    B --> C["Scenario Sampling<br/>(cli._sample_scenarios)"]
    C --> D["Operating Point Sampling<br/>(distributions.py)"]
    C --> E["History Generation<br/>(history.py)"]
    C --> F["Event Generation<br/>(events.py)"]
    D --> G["Scenario Assembly<br/>(scenario.py)"]
    E --> G
    F --> G
    G --> H["Parallel Dispatch<br/>(parallel.py)"]
    H --> I["Simulation Runner<br/>(runner.py)"]
    I --> J["Physics Engine<br/>(engine/simulation.py)"]
    J --> K["Post-Sim Validation<br/>(validation.py)"]
    K -->|ACCEPTED| L["Serialization<br/>(serialization.py)"]
    K -->|REJECTED| M["Logged to Manifest"]
    L --> N["Manifest Update<br/>(manifest.py)"]
    end

    subgraph Phase 2: ML Preparation
    N -->|Manifest & Trajectories| P2A["CLI: prepare-ml<br/>(cli.py)"]
    P2A --> P2B["Config Load<br/>(ml_prep.yaml)"]
    P2B --> P2C["Split Assignment<br/>(ml_prep.py)"]
    P2C --> P2D["Derived Labels<br/>(derived_labels.py)"]
    P2D --> P2E["Organize via Symlinks<br/>(ml_prep.py)"]
    P2E --> P2F["Normalization Stats<br/>(serialization.py)"]
    P2F --> P2G["Window Extraction<br/>(windows.py)"]
    P2G --> P2H["ML Manifest Generation<br/>(ml_prep.py)"]
    end
```

### Core Philosophy

The generator acts strictly as an **orchestration layer** — it crafts dynamic boundary conditions (mass flow and pressure schedules) and feeds them into the authoritative high-fidelity ODE pipeline simulator engine. It does **not** replace simulator physics.

### Key Design Principles

| Principle | Implementation |
|---|---|
| **Deterministic Reproducibility** | Every scenario gets a unique seed derived from the master seed. Full dataset is reproducible. |
| **Physical Validity Enforcement** | 16-check post-simulation validation firewall rejects unphysical results. |
| **No Data Leakage** | Normalization statistics computed on training split only. Window extraction enforces strict temporal causality. |
| **Stratified Coverage** | Latin Hypercube Sampling + stratified split assignment ensures balanced coverage of the operating envelope. |
| **Fault Tolerance** | Failed simulations are caught, logged, and the pipeline continues. Resume support via manifest. |

---

## 2. Configuration System

The configuration follows a **dual-source architecture** with hierarchical YAML inclusion.

### 2.1 Configuration Files

| File | Purpose |
|---|---|
| [`main.yaml`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/configs/main.yaml) | Root config; aggregates sub-configs via `includes:` |
| [`envelope.yaml`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/configs/envelope.yaml) | Operational boundaries (P, Q, T limits for KBA/HRM) |
| [`events.yaml`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/configs/events.yaml) | Event family probabilities and ramp parameters |
| [`windows.yaml`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/configs/windows.yaml) | ML window slicing parameters |
| [`validation.yaml`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/configs/validation.yaml) | Physical validity thresholds |
| [`simulation_config.json`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/configs/simulation_config.json) | Static simulator physics config (pipe geometry, PVT, solver) |

### 2.2 Configuration Dataclass Hierarchy

```mermaid
classDiagram
    GenerationConfig *-- SteadyHoldConfig
    GenerationConfig *-- SimulatorSettings
    GenerationConfig *-- OperatingEnvelope
    GenerationConfig *-- HistoryConfig
    GenerationConfig *-- EventsConfig
    GenerationConfig *-- WindowsConfig
    GenerationConfig *-- SplittingConfig
    GenerationConfig *-- ValidationConfig
    OperatingEnvelope *-- VariableBounds
    ValidationConfig *-- NumericInstabilityThresholds

    class GenerationConfig {
        +SteadyHoldConfig steady_hold
        +SimulatorSettings simulator
        +OperatingEnvelope envelope
        +HistoryConfig history
        +EventsConfig events
        +WindowsConfig windows
        +SplittingConfig splitting
        +ValidationConfig validation
        +float class_a_ratio = 0.5
        +bool save_full_state = False
    }

    class VariableBounds {
        +float nominal
        +float min
        +float max
    }

    class OperatingEnvelope {
        +VariableBounds kba_flow_kg_s
        +VariableBounds inlet_pressure_Pa
        +VariableBounds kba_temperature_K
        +VariableBounds hrm_flow_kg_s
        +VariableBounds hrm_pressure_Pa
        +VariableBounds hrm_temperature_K
        +float hrm_trip_pressure_barg
    }
```

### 2.3 Config Loading & Validation

**File:** [`config.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/config.py)

1. `_load_yaml_with_includes(yaml_path)` recursively resolves `includes:` directives
2. `deep_update(d, u)` merges dictionaries (override wins)
3. `load_generation_config(yaml_path)` loads YAML + JSON, resolves file paths, instantiates all dataclasses
4. `validate_config(config)` performs integrity checks:
   - History pattern weights sum to 1.0
   - Event family weights sum to 1.0
   - Split ratios sum to 1.0
   - Variable bounds: `min ≤ nominal ≤ max`
   - Positive durations and timesteps
   - PVT and elevation file existence

---

## 3. Pipeline Execution Flow

The complete data generation pipeline proceeds through these stages in strict order:

The complete data generation pipeline proceeds through two heavily decoupled phases:

**Phase 1: Simulation Generation**
```
CLI: generate → Config Load (simulation.yaml) → Scenario Sampling → [Per Scenario: Simulation → Validation → Serialization] → Manifest
```

**Phase 2: ML Dataset Preparation**
```
CLI: prepare-ml → Config Load (ml_prep.yaml) → Split Assignment → Label Generation → Split Structuring → Normalization → Window Extraction → ML Manifest
```

---

## Step 1 — CLI Entry & Bootstrap

**File:** [`cli.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/cli.py) → `main()` → `cmd_generate(args)`

**Entry point:** `python -m data_generation generate --config <yaml> --output <dir> [options]`

### CLI Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--config` | str | **required** | Path to `main.yaml` |
| `--output` | str | **required** | Output directory |
| `--n-scenarios` | int | `100` | Total scenarios to generate |
| `--seed` | int | `42` | Master random seed |
| `--workers` | int | `1` | Parallel worker count |
| `--max-failures` | int | `0` | Abort threshold (0 = unlimited) |
| `--dry-run` | flag | `False` | Sample without simulating |
| `--resume` | flag | `False` | Resume from existing manifest |
| `--overwrite` | flag | `False` | Overwrite existing output |
| `--save-full-state` | flag | `False` | Save full 2D spatial matrices |
| `--scenario-family` | str | `None` | Force a specific event family |
| `--split` | str | `None` | Force all scenarios to one split |
| `--scenario-file` | str | `None` | Load pre-defined scenarios from YAML |

### Bootstrap Actions

1. **Load config** via `load_generation_config(args.config)`
2. **Validate config** via `validate_config(config)`
3. **Prepare output directory** (optionally overwrite existing)
4. **Archive metadata** — saves `generation_config.json` with both generator YAML and simulator JSON configs (with boundary condition keys stripped to prevent collision with synthetic generation)
5. **Initialize manifest** — creates `ManifestManager` with version tracking and config hash

> [!IMPORTANT]
> The following boundary condition keys are **stripped** from the base simulator config before archiving, because they are dynamically overridden during synthetic generation:
> `mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`, `bc_mode`, `inlet_times_hr`, `inlet_abs_values`, `inlet_transition`, `outlet_times_hr`, `outlet_abs_values`, `outlet_transition`, `inlet_file`, `outlet_file`, `tm_file`, `ss_file`, `ss_matching_data`

---

## Step 2 — Configuration Loading & Validation

**File:** [`config.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/config.py)

### Loading Process

```mermaid
flowchart LR
    A["main.yaml"] -->|includes| B["envelope.yaml"]
    A -->|includes| C["events.yaml"]
    A -->|includes| D["windows.yaml"]
    A -->|includes| E["validation.yaml"]
    A -->|references| F["simulation_config.json"]
    B --> G["deep_update merge"]
    C --> G
    D --> G
    E --> G
    F --> G
    G --> H["GenerationConfig dataclass"]
```

### Key Physical Defaults (from `simulation_config.json`)

| Parameter | Value | Unit |
|---|---|---|
| Pipe length | 450,085 | m (~450 km) |
| Pipe diameter | 0.9398 | m (~37 in) |
| Pipe wall thickness | 0.0254 | m |
| Roughness | 0.00001 | m |
| Spatial nodes | 100 | — |
| Solver method | RK45 | — |
| Solver rtol | 1×10⁻⁶ | — |
| Solver atol | 1×10⁻⁹ | — |
| Max step | 60.0 | s |
| HRM trip pressure | 40.0 | barg |
| Gas composition | CH₄ 96.4%, N₂ 2.2%, C₂H₆ 1.2% | mol% |

---

## Step 3 — Scenario Sampling

**File:** [`cli.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/cli.py) → `_sample_scenarios()`

This function pre-generates all **lightweight `Scenario` dataclass instances** before any heavy simulation begins. The process is entirely deterministic from the master seed.

### 3.1 Split Proportions

The ratios for ML dataset splitting are defined in `ml_prep.yaml` but loosely referenced during scenario generation to estimate volume requirements. The actual assignment strictly happens in Phase 2.

```

### 3.2 Per-Scenario Procedural Generation

For each scenario `i` in `range(n_scenarios)`:

1. **Generate scenario ID**: `f"S{i:06d}"` (e.g., `S000001`)
2. **Derive deterministic seed**: `s_seed = rng.integers(0, 2³² - 1)`, then create isolated RNG: `s_rng = np.random.default_rng(s_seed)`
3. **Classify scenario class**:
   - `"A"` (clean baseline) with probability `config.class_a_ratio` (default 50%)
   - `"B"` (complex dynamic history) with probability `1 - class_a_ratio`
4. **Select event family** from weighted distribution (e.g., `inlet_shutdown: 0.25`, `inlet_reduction: 0.20`, ...)
5. **Select history pattern** from weighted distribution (e.g., `stable: 0.30`, `slow_drift: 0.20`, ...)
6. **Calculate simulation timeline**:
   - `steady_hold_dur_hr` = `config.steady_hold.duration_minutes / 60.0` (default: 30 min → 0.5 hr)
   - For Class A: `dyn_hist_dur_hr = 0.0`, pattern forced to `"stable"`
   - For Class B: `dyn_hist_dur_hr` sampled from `config.history.duration_minutes`
   - `total_pre_incident_hr = steady_hold_dur_hr + dyn_hist_dur_hr`
   - `sim_end = total_pre_incident_hr × 3600 + 12 × 3600` (always 12 hours post-event)
7. **Sample operating point** → [Step 4](#step-4--operating-point-sampling-distributions)
8. **Generate history** → [Step 5](#step-5--pre-event-history-generation)
9. **Generate event** → [Step 6](#step-6--transient-event-generation)
10. **Assemble Scenario dataclass** → [Step 7](#step-7--scenario-assembly)

### 3.3 Deferred Assignment

After all scenarios are sampled and simulated, the results are stored un-split. The **stratified re-assignment** ensures each `scenario_family` is proportionally represented across `train/validation/test` splits, but this step is executed strictly by `ml_prep.py` in Phase 2.

---

## Step 4 — Operating Point Sampling (Distributions)

**File:** [`distributions.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/distributions.py)

### 4.1 Steady-State Flow Bounds Calculation

Since mass flow in = mass flow out at steady state, the valid range is the **intersection** of KBA and HRM flow bounds:

$$Q_{\min} = \max(Q_{\text{KBA,min}}, Q_{\text{HRM,min}})$$
$$Q_{\max} = \min(Q_{\text{KBA,max}}, Q_{\text{HRM,max}})$$

If $Q_{\min} > Q_{\max}$, a `ValueError` is raised (physically impossible steady state).

### 4.2 Operating Point Sampling

`sample_operating_point(rng, envelope)` produces a 5-dimensional initial condition:

| Variable | Source Bounds | Sampling |
|---|---|---|
| `mass_flow` (kg/s) | Intersection of KBA/HRM flow bounds | Uniform |
| `p_inlet` (Pa) | `inlet_pressure_Pa` | Uniform |
| `p_outlet` (Pa) | `hrm_pressure_Pa` | Uniform |
| `T_inlet` (K) | `kba_temperature_K` | Uniform |
| `T_outlet` (K) | `hrm_temperature_K` | Uniform |

### 4.3 Advanced Sampling Strategies

| Strategy | Function | Use Case |
|---|---|---|
| **Uniform random** | `sample_operating_point()` | Default for ML training |
| **Near-boundary** | `sample_near_boundary()` | Edge-case enrichment (within bottom/top 20% of range) |
| **Latin Hypercube** | `generate_lhs_operating_points()` | Stratified 5D coverage using `scipy.stats.qmc` |
| **Grid sweep** | `generate_grid_sweep_operating_points()` | Deterministic combinatorial mesh for verification |

---

## Step 5 — Pre-Event History Generation

**File:** [`history.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/history.py)

### Purpose

Real pipelines are rarely in perfect steady-state before an upset. Pre-event histories prevent ML models from overfitting to idealized conditions.

### Timeline Structure

```
|←── steady_hold ──→|←── dynamic_history ──→|←── EVENT ──→|
0                   t_hold                  t_event        t_end
```

Every history **starts with a mandatory steady-state hold** (default 30 min) to let initialization waves dissipate, then transitions into a dynamic pattern, and **always ends exactly at the baseline flow rate** at the event onset.

### 7 Supported History Patterns

| # | Pattern | Description | Key Parameters |
|---|---|---|---|
| H1 | `stable` | Constant baseline, minor perturbations | Steps every ~30 min |
| H2 | `slow_drift` | Random initial flow drifting gradually to baseline | Full-duration ramp |
| H3 | `ramp` | Deliberate operator setpoint change | Random start point, ramp duration 10-30% of history |
| H4 | `oscillation` | Sinusoidal compressor cycling | Period: 0.5–2.0 hr, Amplitude: 1–10% of baseline |
| H5 | `multiple_disturbances` | 2–3 discrete step changes | Random magnitudes within envelope |
| H6 | `recovery_before_event` | Disturbance + recovery prior to event | Recovery completes before event onset |
| H7 | `near_boundary` | Operation at 5% of min/max limit for 80% of duration | Then ramps back to baseline |

### Output Format

```python
(times_hr, values, transition_times)
# e.g., ([0.0, 0.5, 1.0, 2.5], [100.0, 100.0, 80.0, 100.0], [0.0, 0.0, 0.1, 0.3])
```

---

## Step 6 — Transient Event Generation

**File:** [`events.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/events.py)

### 6.1 Event Families

| # | Family | Boundary | Description |
|---|---|---|---|
| E1 | `inlet_shutdown` | Inlet (KBA) | Complete flow loss. Target usually 0.0 kg/s. Ramp: 0.01–0.2 hr. |
| E2 | `inlet_reduction` | Inlet (KBA) | Partial flow loss. Target: `[envelope.min, baseline × 0.8]`. |
| E3 | `inlet_recovery` | Inlet (KBA) | Flow increase (1.2×–5.0× baseline), capped by envelope max. |
| E4 | `outlet_withdrawal_change` | Outlet (HRM) | Demand shift. Direction depends on baseline position vs. envelope center. |
| E5 | `combined_disturbance` | Both | Simultaneous disturbance within intersection of KBA/HRM bounds. |
| E6 | `maintenance_intervention` | Inlet (KBA) | Down-ramp → hold (1–4 hr) → recovery to baseline. |
| E7 | `no_event_control` | None | Flat baseline (negative control for ML). |

### 6.2 EventDefinition Dataclass

```python
@dataclass
class EventDefinition:
    event_type: str          # 'kba_flow', 'hrm_flow', 'combined', 'none'
    event_time_hr: float     # Onset time in hours
    initial_value: float     # Pre-event baseline flow [kg/s]
    target_value: float      # Destination flow [kg/s]
    ramp_duration_hr: float  # Transition duration [hours]
    hold_duration_hr: float  # Optional: maintenance hold duration
    recovery_time_hr: float  # Optional: recovery start time
    recovery_target: float   # Optional: post-recovery flow rate
```

### 6.3 Schedule Conversion

`event_to_schedule(event, t_end_hr)` converts an `EventDefinition` into piecewise vectors:

```python
{
    'times_hr':        [t_event, t_event + ramp, ..., t_end],
    'values':          [initial, target, ..., final],
    'transition_time': [0.0, ramp_dur, ..., 0.0]
}
```

### 6.4 Key Constraints

- **Ramp duration cap**: `min(1.0 hr, (t_end - t_event) × 0.5)` — ensures transient fully develops
- **Physical bounds**: All target values are strictly clamped to the `OperatingEnvelope`
- **Combined events**: Use the **intersection** of KBA and HRM bounds

---

## Step 7 — Scenario Assembly

**File:** [`scenario.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/scenario.py)

The `Scenario` dataclass packages everything into a single, self-contained, serializable object:

```python
@dataclass
class Scenario:
    scenario_id: str                    # "S000001"
    seed: int                           # Deterministic per-scenario seed
    scenario_family: str                # "inlet_shutdown", "outlet_withdrawal_change", etc.
    history_pattern: str                # "stable", "slow_drift", "oscillation", etc.
    initial_conditions: Dict[str, float] # {mass_flow, p_inlet, p_outlet, T_inlet, T_outlet}
    pre_event_schedule: Dict[str, Any]  # History boundary schedule
    event_schedule: Dict[str, Any]      # Main event boundary schedule
    post_event_schedule: Dict[str, Any] # Post-event boundary schedule
    simulation_start: float             # 0.0 seconds
    event_time: float                   # Onset time in seconds
    simulation_end: float               # Total duration in seconds
    output_sampling_interval: float     # ML resampling dt (seconds)
    scenario_class: str                 # "A" (baseline) or "B" (complex)
    steady_hold_duration: float         # Mandatory initial hold (seconds, default 1800)
    dynamic_history_duration: float     # Pre-event dynamics (seconds)
    total_pre_incident_duration: float  # hold + dynamics (seconds)
    split: str                          # "train", "validation", "test"
```

---

## Step 8 — Simulation Execution (Runner)

**File:** [`runner.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/runner.py)

The runner is the **critical bridge** between the abstract data generation framework and the physical pipeline simulation engine.

### 8.1 Boundary Condition Construction

`build_boundary_conditions(scenario, config) → BoundaryConditions`

1. **Determines schedules**: Based on `scenario_family`, selects which schedule controls inlet (KBA) vs outlet (HRM):
   - KBA events → event schedule drives inlet, pre-event schedule drives outlet
   - HRM events → event schedule drives outlet, pre-event schedule drives inlet
2. **Builds continuous functions** via `make_absolute_bc(times_hr, values, transition)`:
   - Converts hours → seconds
   - Computes linear ramp segments
   - Returns a callable backed by `scipy.interpolate.interp1d`
   - Caps at `t = 1×10¹⁰` seconds
3. **Creates temperature boundaries** as constant functions

### 8.2 Simulation Configuration Translation

`run_single_scenario(scenario, config) → SimulationResult`

Translates generation configs into engine dataclasses:

| Generation Config | Engine Dataclass | Key Fields |
|---|---|---|
| `config.simulator` | `PipelineConfig` | length=450,085 m, diameter, roughness, n_nodes |
| `config.simulator` | `FluidConfig` | fluid name, viscosity |
| `scenario.initial_conditions` | `OperatingConditions` | mass_flow, p_inlet, p_outlet, T_inlet, T_outlet |
| `config.simulator` | `SimulationConfig` | t_end, rtol, atol, max_step |
| `config.simulator` | `DataFilesConfig` | PVT lookup table path, elevation profile path |

> [!IMPORTANT]
> **Gauge-to-absolute pressure conversion**: `hrm_trip_pressure = barg × 1e5 + 101325.0 Pa`

### 8.3 Simulation Execution

```python
results = ISG.run_pipeline_simulation(
    pipeline_config, fluid_config, operating_cond, sim_config,
    data_files_config, fixed_mass_flow=True,
    boundary_conditions_override=boundary_conditions
)
```

- `fixed_mass_flow=True`: Forces the steady-state solver to honor the sampled mass flow
- `boundary_conditions_override`: Bypasses the engine's default BC logic with our synthetic schedules
- **stdout is redirected to `/dev/null`** to suppress engine logging clutter

### 8.4 Result Extraction

From the raw engine output, the runner extracts:

| Variable | Source Node | Array Shape |
|---|---|---|
| `kba_pressure` | Node 0 (inlet) | 1D (timesteps,) |
| `kba_flow` | Segment 0 (inlet) | 1D |
| `kba_temperature` | Node 0 | 1D |
| `hrm_pressure` | Node N-1 (outlet) | 1D |
| `hrm_flow` | Segment N-2 (outlet) | 1D |
| `hrm_temperature` | Node N-1 | 1D |
| `linepack` | Spatial integration of density | 1D |
| `mass_conservation_error` | Integrated boundary vs. storage | scalar |

### 8.5 SimulationResult Dataclass

```python
@dataclass
class SimulationResult:
    status: str                          # "SUCCESS" or "FAILED"
    reason: str                          # Failure explanation
    times: Optional[np.ndarray]          # Adaptive timesteps [s]
    kba_pressure: Optional[np.ndarray]   # Inlet P [Pa]
    kba_flow: Optional[np.ndarray]       # Inlet Q [kg/s]
    kba_temperature: Optional[np.ndarray] # Inlet T [K]
    hrm_pressure: Optional[np.ndarray]   # Outlet P [Pa]
    hrm_flow: Optional[np.ndarray]       # Outlet Q [kg/s]
    hrm_temperature: Optional[np.ndarray] # Outlet T [K]
    linepack: Optional[np.ndarray]       # Pipeline inventory [kg]
    mass_conservation_error: Optional[float]
    full_pressures: Optional[np.ndarray]  # 2D: (nodes × time)
    full_mass_flows: Optional[np.ndarray] # 2D: (segments × time)
    full_temperatures: Optional[np.ndarray] # 2D: (nodes × time)
    solver_metadata: Optional[Dict]
```

---

## Step 9 — Physics Engine Execution

**File:** [`engine/simulation.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/engine/simulation.py) → `run_pipeline_simulation()`

The engine solves the **1D compressible Navier-Stokes equations** (mass + momentum conservation) using SciPy's adaptive ODE solver (`solve_ivp`).

### Algorithm Workflow

1. **Load external data**: Elevation profile (Δz array) + PVT properties (ρ, μ from NPZ lookup tables)
2. **Build friction factor**: Haaland correlation with viscosity dependency
3. **Solve steady-state**: Spatial marching algorithm (BVP at t=0) to find equilibrium pressure profile
4. **Create boundary conditions**: Interpolate time-value schedules into continuous `f(t)` functions
5. **Setup ODE initial conditions**: State vector `y₀ = [P_steady, m_steady]` (N pressures + N-1 mass flows)
6. **Time integration**: `solve_ivp(rhs, [0, t_end], y0, method='RK45', rtol, atol, max_step)`
7. **Post-processing**: Compute line pack (spatial density integration) + mass conservation error

### Key Engine Dataclasses

| Dataclass | Purpose |
|---|---|
| `PipelineConfig` | Geometry: length, diameter, roughness, n_nodes, dz_array |
| `FluidConfig` | Fluid: name, viscosity function |
| `OperatingConditions` | Initial state: mass_flow, p_inlet, p_outlet, T_inlet, T_outlet |
| `SimulationConfig` | Solver: t_end, rtol, atol, max_step |
| `BoundaryConditions` | 4 callable functions: inlet_flow(t), outlet_flow(t), Tinlet(t), Toutlet(t) |
| `DataFilesConfig` | Paths: PVT lookup NPZ, elevation CSV |

---

## Step 10 — Post-Simulation Validation (16 Checks)

**File:** [`validation.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/validation.py)

> [!CAUTION]
> **If ANY check fails, the scenario is REJECTED and discarded from the training dataset.** The failure reason is logged in the manifest.

### Complete Validation Check Inventory

| # | Check Name | Severity | What It Tests | Threshold |
|---|---|---|---|---|
| 0 | `solver_convergence` | FATAL | SciPy ODE solver status | `status == "SUCCESS"` |
| 1 | `finite_values` | P0 | NaN or Inf in P, Q arrays | Zero tolerance |
| 2 | `pressure_validity` | P1 | P within physical limits | `[P_min, P_max]` Pa |
| 3 | `flow_validity` | P1 | Q within velocity limits | `|Q| ≤ flow_max_absolute_kg_s` |
| 4 | `mass_conservation` | P1 | Thermodynamic mass balance | `error ≤ max_error_%` |
| 5 | `temperature_validity` | P1 | T within physical limits | `[T_min, T_max]` K |
| 6 | `boundary_consistency` | P1 | Simulated Q(0) matches IC | `|expected - actual| ≤ tolerance` |
| 7 | `state_continuity_pressure` | P1 | No numerical shockwaves | `|dP/dt| ≤ max_dP_dt` Pa/s |
| 8 | `linepack_bounds` | P1 | Gas inventory realistic | `[LP_min, LP_max]` tonnes |
| 9 | `flow_continuity` | P1 | Fluid acceleration limits | `|dQ/dt| ≤ max_dq_dt` kg/s² |
| 10 | `temperature_continuity` | P1 | Temperature rate limits | `|dT/dt| ≤ max_dT_dt` K/s |
| 11 | `flow_reversal` | P1 | Backflow limits | `Q ≥ max_reverse_flow` (or ≥0) |
| 12 | `max_pressure_drop` | P1 | Friction/distance bounds | `|P_kba - P_hrm| ≤ max_drop` Pa |
| 13 | `min_delivery_pressure` | P1 | Contractual minimum | `P_hrm ≥ min_delivery` Pa |
| 14 | `numeric_instability` | P1 | Ringing + Total Variation | Flips/30min + TV/range ratio |
| 15 | `full_duration` | P1 | Solver reached t_end | `|t_actual - t_end| < 1.0 s` |
| 16 | `steady_hold` | P1 | Initial hold was truly flat | Drift within tolerances |

### 10.1 Detailed Check Descriptions

#### Check 14: Numeric Instability (Ringing & Total Variation)

Applied to 5 channels: `KBA_P`, `HRM_P`, `KBA_Q`, `HRM_Q`, `LINEPACK`

**Ringing detection**: Counts sign flips in the derivative. Maximum allowed flips scales with duration:
$$\text{max\_flips} = \text{max\_flips\_per\_30\_min} \times \frac{\text{duration\_min}}{30.0}$$

**Total Variation test**:
$$\frac{\sum |x_{i+1} - x_i|}{\max(x) - \min(x)} \leq \text{max\_tv\_ratio}$$
Skipped if range < 10⁻³ (flat signal).

#### Check 16: Steady-State Hold Validation

During the initial `steady_hold_duration` window (`0 ≤ t ≤ t_hold`):
- Verifies that pressure, flow, and temperature drift within configured tolerances
- Absolute flow drift tolerance: **0.1 kg/s** (hardcoded)
- Relative tolerance: `tolerance_pct × |nominal|` with floor of 10⁻⁶

### ValidationResult

```python
@dataclass
class ValidationResult:
    status: str                  # "ACCEPTED" or "REJECTED"
    reason: str                  # Human-readable explanation
    checks: Dict[str, bool]      # Per-check pass/fail breakdown
```

---

## Step 11 — Data Serialization

**File:** [`serialization.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/serialization.py)

### 11.1 Trajectory Serialization

`save_trajectory(result, scenario, output_path)`

Each accepted scenario is saved as a **compressed Apache Parquet file** with embedded metadata.

#### DataFrame Schema (per trajectory)

| Column | Type | Unit | Description |
|---|---|---|---|
| `time_s` | float64 | s | Simulation timestamp (adaptive, non-uniform) |
| `inlet_pressure_Pa` | float64 | Pa | Upstream inlet pressure |
| `kba_flow_kg_s` | float64 | kg/s | Upstream inlet mass flow rate |
| `kba_temperature_K` | float64 | K | Upstream gas temperature |
| `hrm_pressure_Pa` | float64 | Pa | Downstream outlet pressure |
| `hrm_flow_kg_s` | float64 | kg/s | Downstream outlet mass flow rate |
| `hrm_temperature_K` | float64 | K | Downstream gas temperature |
| `linepack_kg` | float64 | kg | Total pipeline gas inventory |
| `net_boundary_flow_kg_s` | float64 | kg/s | `Q_in - Q_out` (instantaneous) |
| `P_node_0..N-1` | float64 | Pa | Optional: full spatial pressure (if `save_full_state`) |
| `F_seg_0..M-1` | float64 | kg/s | Optional: full spatial flow (if `save_full_state`) |
| `T_node_0..N-1` | float64 | K | Optional: full spatial temperature (if `save_full_state`) |

#### Embedded Metadata

The `Scenario.to_dict()` JSON is embedded directly into the **Parquet schema metadata** via PyArrow, making each file completely self-describing:

```python
custom_metadata = {'scenario': json.dumps(scenario.to_dict())}
table = table.replace_schema_metadata(custom_metadata)
```

---

## Step 12 — Manifest Management

**File:** [`manifest.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/manifest.py)

The manifest is a **centralized ledger** saved as `manifest.parquet` that tracks every generation attempt.

### Manifest Schema

| Column | Type | Description |
|---|---|---|
| `scenario_id` | str | Unique ID (`S000001`) |
| `status` | str | `ACCEPTED` or `REJECTED` |
| `reason` | str | Failure reason (or "Passed all checks") |
| `split` | str | `train`, `validation`, or `test` |
| `output_path` | str | Relative path to trajectory `.parquet` file |
| `scenario_family` | str | Event family name |
| `history_pattern` | str | Pre-event history pattern |
| `seed` | int | Per-scenario random seed |
| `pattern` | str | History pattern (duplicate for queries) |

### Resume Support

`ManifestManager.is_completed(scenario_id)` checks if a scenario was already processed, enabling crash-resilient resumption.

---

## Step 13 — Parallel Orchestration

**File:** [`parallel.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/parallel.py)

### Parallel Architecture

```mermaid
flowchart TD
    M["Main Process"] -->|distribute| W1["Worker 1"]
    M -->|distribute| W2["Worker 2"]
    M -->|distribute| W3["Worker N"]
    W1 -->|writes .parquet| D["Disk"]
    W2 -->|writes .parquet| D
    W3 -->|writes .parquet| D
    W1 -->|returns status dict| M
    W2 -->|returns status dict| M
    W3 -->|returns status dict| M
    M -->|updates| MF["manifest.parquet"]
```

### `run_parallel(scenarios, config, manifest, output_dir, n_workers)`

1. Filters scenarios already completed (resume support)
2. Creates `multiprocessing.Pool(n_workers)`
3. Maps scenarios to worker function via `pool.imap_unordered`
4. Each worker independently:
   - Builds boundary conditions
   - Runs the full pipeline simulation
   - Validates results (16 checks)
   - Serializes to disk
   - Returns minimal status dict
5. Main process updates manifest with results
6. Progress tracked via `tqdm`

### Worker Memory Management

Workers write full results **directly to disk** and return only a small status dictionary to the main process, preventing memory exhaustion on large datasets.

---

## Phase 2: Step 14 — ML Split Assignment & Routing

**File:** [`ml_prep.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/ml_prep/ml_prep.py)

### Process

1. **Initialization:** Run `python -m data_generation prepare-ml --dataset <path> --config data_generation/configs/ml_prep.yaml`
2. **Stratified Splitting:** The script reads `manifest.parquet` (from Phase 1) and groups accepted scenarios by `scenario_family`. It deterministically assigns each scenario to `train`, `validation`, or `test` according to `ml_prep.yaml` ratios (e.g., 70/15/15), ensuring no family is under-represented.
3. **Derived Labels:** Computes ML-specific target metrics such as `critical_pressure_time_s` (time until boundary violation) and `linepack_recovery_time_s` directly from the full trajectories.
4. **Filesystem Organization:** Creates a strict filesystem hierarchy (`train/`, `validation/`, `test/`) and populates them using OS-level symlinks to the original trajectory files (preventing massive duplication).

---

## Phase 2: Step 15 — Normalization & Derived Labels

**File:** [`serialization.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/serialization.py) → `compute_and_save_normalization()`

### Normalization Process

1. Filter to `status == 'ACCEPTED'` AND `split == 'train'` only
2. Load all training trajectory Parquet files
3. Concatenate into single DataFrame
4. Compute statistics for every non-time column:

```python
stats[column] = {
    "mean": float,   # For StandardScaler
    "std": float,    # For StandardScaler
    "min": float,    # For MinMaxScaler
    "max": float,    # For MinMaxScaler
    "p05": float,    # Robust min (5th percentile)
    "p95": float     # Robust max (95th percentile)
}
```

5. Save as `metadata/normalization.json`

> [!WARNING]
> **Data Leakage Prevention**: Normalization is computed **exclusively on the training split**. Including validation or test data would constitute data leakage and invalidate model evaluation.

---

## Phase 2: Step 16 — ML Window Extraction

**File:** [`windows.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/ml_prep/windows.py)

### 15.1 Purpose

Converts continuous, variable-step ODE trajectories into fixed-interval, ML-ready input/target pairs.

### 15.2 Resampling

The raw ODE solver output has **adaptive time steps** (non-uniform). ML models require **regular intervals**:

```python
target_times = np.arange(t_min, t_max + dt, dt)  # e.g., every 60s
resampled = pd.merge_asof(target_times_df, raw_df, on='time_s', direction='backward')
```

Using `direction='backward'` ensures **strictly causal interpolation** (no future data leakage).

### 15.3 Sliding Window Extraction

```
|←──── history_length ────→|←──── forecast_horizon ────→|
                           t_start
                    (reference border)
```

For each reference time `t_start`, moving by `stride`:
- **History slice**: `[t_start - hist_len, t_start]` (inclusive of t_start)
- **Target slice**: `(t_start, t_start + fcst_len]` (exclusive of t_start)

> [!IMPORTANT]
> The strict exclusion of `t_start` from the target slice guarantees **zero temporal data leakage**.

### 15.4 Window Classification

Each window is classified based on pressure/flow variation in the target horizon:

| Class | Condition | Description |
|---|---|---|
| `steady_state` | ΔP < 50 kPa | Flat, no significant dynamics |
| `mild_transient` | 50 kPa ≤ ΔP ≤ 300 kPa and ΔQ ≤ 15 kg/s | Moderate dynamics |
| `heavy_transient` | ΔP > 300 kPa or ΔQ > 15 kg/s | Strong dynamics |

### 15.5 Steady-State Downsampling

To prevent models from overfitting to flat predictions:
- `steady_state` windows are kept with probability `keep_steady_state_ratio` (default 5%)
- Exception: explicitly stable scenarios always keep their windows

### 15.6 Window Partitioning for ML

Each window is serialized with 3 partitions:

| Partition | Contents | Role |
|---|---|---|
| `history` | All states up to t_start | Model input (encoder) |
| `future_prescribed_inputs` | Future boundary flows (Q_kba, Q_hrm) | Model input (decoder) |
| `future_responses` | Future pressures, temperatures, linepack | Model target (prediction) |

### MLWindow Dataclass

```python
@dataclass
class MLWindow:
    scenario_id: str
    t_start: float
    mode: str            # "forecasting" or "what_if"
    history_df: DataFrame
    target_df: DataFrame
    metadata: Dict
    window_class: str    # "steady_state", "mild_transient", "heavy_transient"
```

---

## Step 16 — Quality Assurance Analysis

**File:** [`qa_analysis.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/analysis/qa_analysis.py)

### 16.1 QA Severity Levels

| Level | Meaning | Impact |
|---|---|---|
| **P0** (Critical) | Prevents model training | → `NOT_TRAINING_READY` |
| **P1** (High) | Physical/numerical anomaly | → `TRAINING_READY_WITH_WARNINGS` |
| **P2** (Info) | Distribution/mild irregularity | → Advisory only |

### 16.2 Complete QA Check Inventory (10 Sections)

#### Section 1: Manifest Integrity
- Schema validation (required columns exist)
- Scenario ID uniqueness
- Valid split labels

#### Section 2: File Existence
- All accepted trajectories exist on disk

#### Section 3: Schema Consistency
- All trajectories have the 8 expected columns

#### Section 4: Numerical Validity
- Zero NaN/Inf values across all numeric columns
- Pressure within `[10 bar, 100 bar]`
- Flow within `[-50, 500]` kg/s
- Linepack within `[0, 50,000 tonnes]`

#### Section 5: Temporal Integrity
- Time vector strictly monotonically increasing
- No pressure jumps > 5 bar between consecutive points

#### Section 6: Physical Validity
- Steady-state warmup stability (first 1800s): P_std < 0.5 bar, Q_std < 0.5 kg/s
- Mass balance: `|ΔLP - ∫(Q_in - Q_out)dt| / max(|ΔLP|, |∫|, 1.0) ≤ 5%`
- Cross-variable: reverse P gradient (P_kba < P_hrm - 1 bar) < 10% of timesteps

#### Section 7: Duplicate Detection
- Checks for duplicate random seeds across accepted scenarios

#### Section 8: Split Leakage
- No scenario_id appears in multiple splits

#### Section 9: Normalization Validation
- `metadata/normalization.json` exists and contains valid statistics

#### Section 10: Window Integrity
- Window files exist with correct partition labels
- **Temporal leakage check**: `t_history_max < t_future_min`

### 16.3 Dataset Verdict

```python
if any P0 failure:   verdict = "NOT_TRAINING_READY"
elif any P1 failure:  verdict = "TRAINING_READY_WITH_WARNINGS"
else:                 verdict = "TRAINING_READY"
```

### 16.4 Persistence Baseline Benchmark

Computes a naive "last-value" persistence forecast benchmark:
- **Pressure MAE** and **95th percentile** (in bar)
- **Linepack MAE** and **95th percentile** (in tonnes)

This establishes the **minimum bar** the ML model must beat.

---

## Step 17 — Report Generation & Dashboard

### 17.1 Report Generator

**File:** [`generate_report.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/analysis/generate_report.py)

Produces:
- `report.txt` — Text summary with trajectory statistics, manifest breakdown, window statistics
- `plot_pressures.png` — Overlaid KBA/HRM pressure trajectories (all scenarios)
- `plot_flows.png` — Overlaid mass flow trajectories
- `plot_temperatures.png` — Overlaid temperature trajectories
- `plot_linepack.png` — Overlaid linepack trajectories
- `hist_initial_pressures.png` — Sampling coverage histogram with KDE
- `hist_initial_flows.png` — Flow sampling histogram
- `hist_global_pressures.png` — Time-aggregated pressure density

### 17.2 Interactive Dashboard

**File:** [`dashboard.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/analysis/dashboard.py)

Streamlit + Plotly + DuckDB web dashboard with 4 tabs:

| Tab | Content |
|---|---|
| **Global Overview** | Success rates, family/pattern/split distributions, window class analytics |
| **Scenario Trajectories** | Browse individual trajectories with interactive Plotly charts |
| **Window Explorer** | Inspect ML windows, visualize history/future partitions |
| **Configuration** | View archived config and normalization statistics |

### 17.3 Showcase Generator

**File:** [`showcase.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/analysis/showcase.py)

Generates exactly **one scenario per event family** for visual verification, producing isolated reports under `data_generation/event_showcase/`.

---

## Output Directory Structure

```
output_dir/
├── manifest.parquet                  # Central ledger of all scenarios
├── metadata/
│   ├── generation_config.json        # Archived configuration
│   └── normalization.json            # Train-split normalization statistics
├── train/
│   ├── trajectories/
│   │   ├── S000001.parquet
│   │   ├── S000003.parquet
│   │   └── ...
│   └── windows/
│       ├── S000001_windows.parquet
│       └── ...
├── validation/
│   ├── trajectories/
│   │   └── ...
│   └── windows/
│       └── ...
├── test/
│   ├── trajectories/
│   │   └── ...
│   └── windows/
│       └── ...
├── rejected/
│   └── trajectories/
│       └── ...                       # Failed scenarios (for debugging)
├── report.txt                        # Text summary
├── plot_pressures.png                # Visual diagnostics
├── plot_flows.png
├── plot_temperatures.png
├── plot_linepack.png
├── hist_initial_pressures.png
├── hist_initial_flows.png
└── hist_global_pressures.png
```

---

## Module Reference Map

```mermaid
graph LR
    subgraph "User Interface"
        CLI["cli.py"]
        DASH["analysis/dashboard.py"]
        SHOW["analysis/showcase.py"]
        REP["analysis/generate_report.py"]
        SCEN_CONF["scenario_configurator.py"]
    end

    subgraph "Configuration"
        CFG["config.py"]
        YAML["configs/*.yaml"]
        JSON["simulation_config.json"]
    end

    subgraph "Scenario Construction"
        DIST["simulation/distributions.py"]
        HIST["simulation/history.py"]
        EVT["simulation/events.py"]
        SCEN["simulation/scenario.py"]
    end

    subgraph "Execution"
        PAR["simulation/parallel.py"]
        RUN["simulation/runner.py"]
        ENG["engine/simulation.py"]
    end

    subgraph "Validation & QA"
        VAL["simulation/validation.py"]
        QA["analysis/qa_analysis.py"]
        COV["simulation/coverage.py"]
    end

    subgraph "Data Management"
        SER["simulation/serialization.py"]
        MAN["simulation/manifest.py"]
        WIN["ml_prep/windows.py"]
    end

    CLI --> CFG
    CFG --> YAML
    CFG --> JSON
    SCEN_CONF -.-> YAML
    SCEN_CONF -.-> JSON
    CLI --> DIST
    CLI --> HIST
    CLI --> EVT
    DIST --> SCEN
    HIST --> SCEN
    EVT --> SCEN
    SCEN --> PAR
    PAR --> RUN
    RUN --> ENG
    ENG --> VAL
    VAL --> SER
    SER --> MAN
    CLI --> WIN
    MAN --> QA
    QA --> REP
```

---

## Complete Validation Thresholds Reference

### Per-Scenario Validation ([`validation.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/simulation/validation.py))

| Parameter | Default Value | Unit |
|---|---|---|
| `pressure_min_Pa` | 1,000,000 | Pa (10 bar) |
| `pressure_max_Pa` | 10,000,000 | Pa (100 bar) |
| `flow_max_absolute_kg_s` | 500.0 | kg/s |
| `temperature_min_K` | 200.0 | K |
| `temperature_max_K` | 400.0 | K |
| `mass_conservation_max_error` | 5.0 | % |
| `boundary_consistency_min_tolerance` | 1.0 | kg/s |
| `boundary_consistency_percent_tolerance` | 5.0 | % |
| `state_continuity_max_dP_dt_Pa_s` | 1,000,000 | Pa/s |
| `linepack_min_tonnes` | 5,000 | tonnes |
| `linepack_max_tonnes` | 50,000 | tonnes |
| `flow_continuity_max_dq_dt` | 50.0 | kg/s² |
| `temperature_continuity_max_dT_dt` | 1.0 | K/s |
| `flow_reversal_max_reverse_kg_s` | -100.0 | kg/s |
| `max_pressure_drop_Pa` | 4,000,000 | Pa (40 bar) |
| `min_delivery_pressure_Pa` | 3,000,000 | Pa (30 bar) |
| `nominal_target_linepack_kg` | 28,300,115.6 | kg |
| `max_flips_per_30_min` | 10.0 | count |
| `max_tv_ratio` | 5.0 | ratio |
| `full_duration_tolerance` | 1.0 | s |
| `steady_hold_flow_abs_tolerance` | 0.1 | kg/s |

### Dataset-Level QA ([`qa_analysis.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/analysis/qa_analysis.py))

| Parameter | Value | Unit |
|---|---|---|
| `PRESSURE_MIN_PA` | 1,000,000 | Pa (10 bar) |
| `PRESSURE_MAX_PA` | 10,000,000 | Pa (100 bar) |
| `FLOW_MIN_KG_S` | -50.0 | kg/s |
| `FLOW_MAX_KG_S` | 500.0 | kg/s |
| `LINEPACK_MIN_KG` | 5,000,000 | kg |
| `LINEPACK_MAX_KG` | 50,000,000 | kg |
| `STEADY_STATE_PRESSURE_STD_MAX_PA` | 50,000 | Pa (0.5 bar) |
| `STEADY_STATE_FLOW_STD_MAX_KG_S` | 0.5 | kg/s |
| `STEADY_STATE_WINDOW_S` | 1,800 | s (30 min) |
| `MASS_BALANCE_MAX_RELATIVE_ERROR` | 0.05 | (5%) |
| `MAX_PRESSURE_JUMP_PA` | 500,000 | Pa (5 bar) |

### Window Classification ([`windows.py`](file:///home/zarita/Desktop/ISG%20PIPELINE/KBA-HRM%20PIPELINE%20(STABLE%203-9-26)/data_generation/ml_prep/windows.py))

| Class | ΔP Threshold | ΔQ Threshold |
|---|---|---|
| `steady_state` | < 50 kPa | — |
| `mild_transient` | 50–300 kPa | ≤ 15 kg/s |
| `heavy_transient` | > 300 kPa | > 15 kg/s |
| Steady-state keep ratio | 5% (downsampled) | — |

---

> [!TIP]
> To run the full pipeline:
> ```bash
> python -m data_generation generate \
>     --config data_generation/configs/main.yaml \
>     --output data/full_dataset_run \
>     --n-scenarios 1000 \
>     --seed 42 \
>     --workers 8
> ```
> Then inspect results with:
> ```bash
> python -m data_generation.generate_report --dir data/full_dataset_run
> ```

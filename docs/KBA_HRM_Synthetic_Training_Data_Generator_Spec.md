# KBA–HRM Synthetic Training Data Generator
## Implementation Specification for Simulator Repository Agents

**Status:** Implementation specification  
**Target:** High-fidelity KBA–HRM pipeline simulator repository  
**Primary purpose:** Automatically generate high-quality synthetic trajectories for training a fast ML surrogate of simulator behavior at KBA and HRM.

---

## 1. Purpose

Implement an automated synthetic-data generation pipeline around the existing high-fidelity simulator.

The generator must:

1. Start each synthetic case from a valid simulator steady state.
2. Generate realistic pre-event operating histories.
3. Inject controlled operational events.
4. Run the existing high-fidelity transient simulator.
5. Capture simulator outputs at KBA and HRM.
6. Preserve sufficient metadata to reproduce every case.
7. Generate ML-ready temporal windows from trajectories.
8. Support train/validation/test scenario separation without temporal leakage.
9. Support deterministic seeds and parallel execution.
10. Validate every simulation before accepting its data.
11. Never replace, modify, or bypass existing simulator physics.
12. Keep fixed pipeline-specific properties inside simulator configuration.

The resulting dataset is intended for a temporal surrogate such as LSTM/GRU/Transformer.

---

# 2. Project context

The project concerns a KBA–HRM gas pipeline digital twin.

The existing project specification states that the system should answer operational questions concerning:

- when linepack can safely be withdrawn;
- post-event linepack recovery time;
- whether intervention/maintenance is possible without risking nomination;
- scheduling interventions against linepack security;
- off-spec gas plug travel time from KBA to HRM;
- prediction of pipeline response to future circumstances.

The current numerical model discretizes the pipeline and solves coupled transient conservation equations. The project uses high-resolution numerical integration and a precomputed PVT lookup strategy.

The ML generator must therefore treat the existing simulator as the **ground-truth physics model**.

Do not recreate pipeline physics inside data-generation code.

---

# 3. Core design principle

The simulator is the teacher.

```text
operating scenario
        |
        v
high-fidelity simulator
        |
        +---- full internal state
        |
        +---- KBA outputs
        |
        +---- HRM outputs
        |
        +---- linepack / diagnostics
        |
        v
synthetic trajectory
        |
        v
ML training windows
```

ML should learn the simulator mapping, not independently rediscover fixed pipeline properties.

---

# 4. Fixed vs variable parameters

## 4.1 Fixed parameters

Do NOT expose these as ML scenario variables unless existing simulator architecture requires them:

- pipeline geometry;
- node locations;
- pipe diameter;
- wall/roughness properties;
- elevation profile;
- gas composition;
- EOS/PVT configuration;
- fixed thermodynamic properties;
- fixed thermal/environmental properties;
- fixed numerical grid;
- fixed simulator physics;
- fixed pipeline topology.

These remain simulator-owned.

If simulator configuration already handles these properties, generator must reference existing configuration rather than duplicate values.

## 4.2 Variable parameters

Generator should vary only operational/dynamic variables, such as:

- KBA inlet/boundary flow;
- KBA pressure boundary where applicable;
- KBA temperature where operationally variable;
- HRM outlet/withdrawal flow;
- HRM pressure boundary where applicable;
- HRM temperature where operationally variable;
- valve/control states;
- operational interventions;
- event timing;
- event magnitude;
- event ramp duration;
- event duration;
- recovery strategy;
- future operating schedule.

Do not invent variables unsupported by simulator interfaces.

---

# 5. Required repository investigation before implementation

Agent must inspect repository before writing generator code.

Identify:

1. simulator entry point;
2. simulator configuration object;
3. steady-state solver;
4. transient solver;
5. RHS/state-vector construction;
6. pipeline grid;
7. KBA node/index;
8. HRM node/index;
9. pressure units;
10. flow units;
11. temperature units;
12. time units;
13. PVT lookup interface;
14. linepack calculation;
15. mass-balance diagnostics;
16. existing scenario/case configuration;
17. existing output serialization;
18. existing tests;
19. existing logging conventions.

Do not duplicate existing simulator functionality.

Prefer importing/reusing existing functions.

If an existing API is insufficient, add a thin adapter rather than modifying physics code.

---

# 6. Proposed module structure

Preferred structure:

```text
data_generation/
├── __init__.py
├── config.py
├── scenario.py
├── distributions.py
├── history.py
├── events.py
├── runner.py
├── validation.py
├── sampling.py
├── windows.py
├── serialization.py
├── manifest.py
├── parallel.py
└── cli.py
```

Exact location may follow repository conventions.

Recommended responsibilities:

### `config.py`
Generation configuration and schema validation.

### `scenario.py`
Scenario dataclasses/models.

### `distributions.py`
Sampling of operational variables.

### `history.py`
Generation of realistic pre-event operating histories.

### `events.py`
Event definitions and application to operational schedules.

### `runner.py`
Adapter around existing simulator.

### `validation.py`
Physical and numerical acceptance tests.

### `sampling.py`
Scenario sampling and coverage.

### `windows.py`
Conversion of trajectories into supervised ML windows.

### `serialization.py`
Writing trajectory and ML datasets.

### `manifest.py`
Case metadata, hashes, seeds, versions, statistics.

### `parallel.py`
Parallel job execution with deterministic case IDs.

### `cli.py`
Command-line interface.

---

# 7. Scenario abstraction

Every simulation must be represented by a serializable scenario object.

Minimum conceptual schema:

```python
Scenario(
    scenario_id,
    seed,
    scenario_family,
    initial_condition,
    pre_event_schedule,
    event_schedule,
    post_event_schedule,
    simulation_start,
    event_time,
    simulation_end,
    output_sampling_interval,
    metadata,
)
```

Do not hard-code this exact API if repository conventions differ.

The important requirement is that a scenario completely determines a simulation.

---

# 8. Scenario lifecycle

Every case follows:

```text
1. Sample operating envelope
2. Determine valid initial steady state
3. Generate pre-event history
4. Generate event
5. Generate post-event/future operating schedule
6. Run high-fidelity simulator
7. Validate numerical result
8. Extract KBA/HRM outputs
9. Extract auxiliary outputs
10. Store trajectory
11. Generate ML windows
12. Update dataset manifest
```

---

# 9. Initial steady state

Each case must begin from a physically valid steady state.

Use existing steady-state solver.

Do not approximate steady state with arbitrary node values.

The existing simulator determines a steady-state flow such that specified inlet/outlet conditions are satisfied.

The generator must:

```text
sample valid boundary operating point
        |
        v
existing steady-state solver
        |
        v
steady-state state vector
        |
        v
transient simulation start
```

Failed steady-state cases must be rejected and logged.

---

# 10. Pre-event history

This is one of most important requirements.

Do not generate only:

```text
steady state -> event -> future
```

Generate:

```text
steady state
    |
    v
realistic operational history
    |
    v
incident
    |
    v
future response
```

The pre-event history allows temporal ML models to learn dynamic state/linepack memory.

---

# 11. Pre-event history duration

Make duration configurable.

Recommended initial experiments:

```text
15 min
30 min
60 min
120 min
```

Do not assume 60 minutes is optimal.

Dataset generator must support comparing history lengths.

The underlying simulator timestep and ML sampling timestep are independent.

---

# 12. Pre-event history patterns

Generate several families.

## H1 — Stable

Operating conditions remain near nominal.

```text
Q(t) = Q_nominal + small perturbation
```

## H2 — Slow drift

Gradual operating change before event.

## H3 — Ramp

Controlled increase/decrease.

## H4 — Oscillation

Small realistic operational fluctuations.

## H5 — Multiple disturbances

More than one change before target event.

## H6 — Recovery-before-event

Previous disturbance followed by partial recovery.

## H7 — Near-boundary operation

Operate near relevant pressure/flow limits.

The exact ranges must come from simulator-valid operating envelopes.

---

# 13. History generation

History should be generated as piecewise-continuous operational signals rather than independent random values every timestep.

Bad:

```python
Q[t] = random_uniform(...)
```

Preferred:

```text
baseline
   +
slow drift
   +
bounded noise
   +
occasional operational change
```

Use configurable:

- baseline;
- ramp;
- hold;
- perturbation;
- noise amplitude;
- correlation time;
- change frequency.

All generated schedules must remain physically/operationally valid.

---

# 14. Event families

Implement explicit scenario families.

Minimum required families:

### E1 — KBA shutdown

```text
Q_KBA -> 0
```

with configurable ramp.

### E2 — KBA partial reduction

Examples around project operating case:

```text
407 -> 350
407 -> 300
407 -> 288
407 -> 250
407 -> 200
```

These are examples, not hard-coded limits.

### E3 — KBA recovery

```text
reduced flow -> nominal
```

and higher recovery targets where operationally valid.

### E4 — HRM withdrawal change

Increase/decrease withdrawal.

### E5 — Combined KBA/HRM disturbance

Simultaneous boundary changes.

### E6 — Maintenance/intervention

Represent:

```text
event
  -> waiting period
  -> intervention
  -> altered operating condition
  -> recovery
```

### E7 — No-event control

Normal trajectories for baseline training.

---

# 15. Event parameterization

Every event should expose:

```text
event_time
initial_value
target_value
ramp_duration
hold_duration
recovery_time
recovery_target
```

where applicable.

Avoid discontinuous changes unless testing an explicitly instantaneous event.

Generate both:

- fast events;
- slower operational ramps.

The simulator should receive the actual boundary trajectory.

---

# 16. Project-specific scenario weighting

Dataset distribution should not be uniform.

Oversample regions relevant to operator questions:

```text
KBA trip/reduction
+
HRM nominal withdrawal
+
low linepack
+
near-critical pressure
+
recovery
+
maintenance windows
+
off-spec travel conditions
```

The generator must support configurable scenario-family weights.

---

# 17. Sampling methodology

Support at least:

1. random sampling from configured distributions;
2. Latin Hypercube Sampling for continuous scenario parameters;
3. structured grid/parameter sweeps for targeted studies.

Recommended:

```text
Latin Hypercube
+
explicit event matrix
+
edge/stress cases
```

Do not rely only on random Monte Carlo sampling.

---

# 18. Operating envelope

All distributions must be configuration-driven.

Example conceptual configuration:

```yaml
kba_flow:
  nominal: ...
  min: ...
  max: ...

hrm_flow:
  nominal: ...
  min: ...
  max: ...

pre_event:
  duration_minutes: [30, 60, 120]

event:
  ramp_minutes: [...]
```

Do not invent final numerical limits.

Derive limits from existing simulator configuration, historical DCS distributions, engineering constraints, or explicit project configuration.

If no valid limit exists, fail configuration validation rather than silently inventing one.

---

# 19. Sampling near important boundaries

Increase sampling density near:

- critical pressure;
- minimum linepack;
- nominal nomination;
- KBA trip;
- KBA recovery;
- HRM maximum/minimum relevant withdrawal;
- intervention feasibility boundary.

This matters because operator questions are threshold questions.

ML accuracy around thresholds is more important than average accuracy across irrelevant operating states.

---

# 20. Output variables

Minimum ML-visible variables:

```text
timestamp

KBA:
    pressure
    mass flow
    temperature

HRM:
    pressure
    mass flow
    temperature
```

Use existing simulator variable names and units.

Recommended auxiliary outputs:

```text
total linepack
mass-balance residual
event state
boundary values
```

Full internal state may be stored optionally for validation/research.

---

# 21. Do not expose fixed physics to ML

Training feature dataset should not automatically include:

```text
diameter
roughness
elevation
gas composition
EOS parameters
PVT table
node geometry
```

Those belong to fixed simulator configuration.

If future multi-pipeline support is required, add explicit pipeline identity/configuration later as a separate architecture.

---

# 22. ML target formulation

Primary target:

```text
future KBA P/Q/T
future HRM P/Q/T
```

over configurable prediction horizon.

Example:

```text
history:
    previous 60 min

forecast:
    next 360 min
```

Do not hard-code these values.

---

# 23. Window generation

After complete trajectory is generated:

```text
trajectory
    |
    +--> history window
    |
    +--> prediction target
```

Example:

```text
history = [-60 min, 0]
target  = [0, +60 min]
```

Sliding windows may be generated from each trajectory.

However:

**Never split train/test after windowing.**

Split by complete scenario first.

---

# 24. Dataset splitting

Use scenario-level split.

Recommended default:

```text
70% train
15% validation
15% test
```

But exact percentages must be configurable.

No scenario may appear in multiple splits.

No windows derived from same simulation may appear in multiple splits.

---

# 25. Stronger generalization test

Support special test sets.

Example:

```text
IID test
```

Randomly held-out scenarios.

```text
Interpolation test
```

Parameters inside training range but combinations not seen during training.

```text
Edge test
```

Near operating boundaries.

```text
Extrapolation test
```

Limited controlled parameter values beyond dense training region.

```text
Event-combination test
```

Combinations withheld from training.

This is much more informative than random train/test splitting.

---

# 26. Noise augmentation

Simulator outputs are ground truth.

Do not corrupt targets.

Optionally create noisy ML inputs:

```text
observed_input = simulator_input + sensor_noise
```

Support configurable:

- Gaussian noise;
- bias;
- spikes;
- missing samples;
- short dropouts;
- timestamp jitter;
- flatline faults.

Noise model must be disabled by default until validated against actual DCS characteristics.

---

# 27. Sampling frequency

Simulator may run at high numerical resolution.

ML data should have configurable output interval.

Example:

```text
simulator dt = seconds
ML sampling dt = 10/30/60 seconds
```

Do not alter simulator integration timestep merely to reduce dataset size.

Run physics at required numerical resolution; resample outputs afterward.

---

# 28. Numerical validation

Every simulation must pass validation before data is accepted.

Minimum checks:

### Solver success

No integration failure.

### Finite values

No NaN/Inf.

### Pressure validity

No invalid pressure states.

### Temperature validity

No invalid temperature states.

### Flow validity

No unexpected numerical explosions.

### Mass conservation

Use existing simulator material-balance check.

The project already uses mass-balance residual as a physical consistency check.

### Boundary consistency

Verify boundary trajectories were applied as intended.

### State continuity

Detect unexpected discontinuities not caused by explicit event.

---

# 29. Acceptance/rejection

Each case receives:

```text
ACCEPTED
REJECTED
```

Rejected cases must never silently disappear.

Record:

```text
scenario_id
failure_stage
exception
validation_metric
reason
```

Example:

```json
{
  "scenario_id": "S000182",
  "status": "rejected",
  "reason": "steady_state_solver_failed"
}
```

---

# 30. Reproducibility

Every scenario must have deterministic seed.

Use:

```text
master_seed
+
scenario_id
```

to derive independent random seeds.

Store:

```text
generator_version
simulator_version
scenario_seed
config_hash
pipeline_config_hash
```

A dataset sample must be reproducible from metadata.

---

# 31. Case manifest

Maintain machine-readable manifest.

Recommended fields:

```text
scenario_id
seed
scenario_family
generator_version
simulator_version
config_hash
start_time
event_time
end_time
history_duration
forecast_horizon
status
validation_status
output_path
```

Add sampled scenario parameters.

Do not store secrets.

---

# 32. File format

Preferred trajectory format:

```text
Parquet
```

for tabular time series.

Alternative:

```text
HDF5
```

if repository already uses HDF5 or large multidimensional arrays.

Avoid millions of tiny CSV files.

Recommended:

```text
dataset/
├── manifest.parquet
├── train/
│   └── trajectories/
├── validation/
│   └── trajectories/
├── test/
│   └── trajectories/
├── windows/
│   ├── train/
│   ├── validation/
│   └── test/
└── metadata/
    └── generation_config.yaml
```

Follow repository conventions if an existing storage scheme exists.

---

# 33. Full trajectory vs ML windows

Keep both where storage permits.

### Trajectory dataset

Preserves simulator result.

Useful for:

- auditing;
- future feature engineering;
- new ML architectures;
- physics validation.

### Window dataset

Optimized for model training.

Do not destroy original trajectory merely because windows were generated.

---

# 34. Parallel execution

Simulator is computationally expensive.

Generator must support parallel case execution.

Requirements:

- independent scenario seeds;
- no shared mutable simulator state;
- configurable worker count;
- per-case output;
- resumability;
- failed-case isolation.

Preferred:

```text
N worker processes
      |
      +--> scenario 1
      +--> scenario 2
      +--> scenario 3
      ...
```

Do not use unsafe shared simulator objects unless repository explicitly guarantees thread/process safety.

---

# 35. Resume capability

Generator must be restartable.

If:

```text
10,000 scenarios requested
6,347 completed
```

rerunning command must skip valid completed cases.

Use manifest/checkpoint state.

Support:

```bash
--resume
```

or equivalent.

---

# 36. Dry run

CLI must support:

```bash
--dry-run
```

which:

- validates configuration;
- samples scenarios;
- prints scenario statistics;
- performs no expensive simulations.

---

# 37. CLI

Recommended interface:

```bash
python -m data_generation generate \
    --config configs/training_data.yaml \
    --output data/synthetic \
    --n-scenarios 10000 \
    --seed 42 \
    --workers 8
```

Additional:

```bash
--resume
--dry-run
--scenario-family kba_reduction
--split train
--max-failures N
--overwrite
```

Exact command style should follow repository conventions.

---

# 38. Configuration validation

Before simulation:

1. Check all required simulator parameters exist.
2. Check ranges are valid.
3. Check min < max.
4. Check durations are positive.
5. Check event times fit simulation horizon.
6. Check sampling interval is positive.
7. Check scenario weights sum correctly.
8. Check output path is writable.
9. Check simulator configuration is loadable.

Fail fast.

---

# 39. Performance metrics

Generator should report:

```text
scenarios requested
scenarios completed
scenarios rejected
acceptance rate
simulation failures
validation failures
total runtime
mean runtime/case
median runtime/case
P95 runtime/case
throughput cases/hour
storage generated
```

This allows later optimization of data generation.

---

# 40. Coverage metrics

Report distribution of generated data.

At minimum:

```text
KBA flow histogram
HRM flow histogram
KBA pressure histogram
HRM pressure histogram
temperature ranges
linepack range
event magnitude distribution
event duration distribution
history type distribution
scenario-family counts
```

Also report min/max/mean/std/quantiles.

---

# 41. Target-specific coverage

Calculate coverage around project questions.

Examples:

```text
number of cases reaching low-pressure region
number of cases with linepack withdrawal opportunity
number of cases with insufficient recovery margin
number of maintenance-feasible cases
number of maintenance-infeasible cases
number of recovery scenarios
number of off-spec arrival scenarios
```

These labels may be derived after simulator execution.

---

# 42. Derived labels

Where possible, calculate labels directly from simulator outputs rather than manually encoding them.

Examples:

### Critical pressure time

First time pressure crosses configured critical threshold.

```text
t_critical
```

### Linepack recovery time

First time linepack reaches configured recovery criterion.

```text
t_recovery
```

### Intervention feasibility

Boolean:

```text
intervention_feasible
```

### Intervention window

```text
t_start
t_end
```

### Off-spec arrival

```text
t_arrival
```

Only implement these where simulator already exposes required quantities and project configuration defines the threshold.

Do not invent safety thresholds.

---

# 43. Question-oriented dataset

Maintain enough metadata to later answer:

```text
When can linepack be withdrawn?
How long to recover?
Can maintenance happen?
When can maintenance happen?
How long until off-spec reaches HRM?
```

Do not train the generator around direct ML answer labels only.

Preserve underlying trajectories.

---

# 44. Full internal simulator output

Optional but strongly recommended for research/debugging.

For selected scenarios, store:

```text
P(x,t)
Q(x,t)
T(x,t)
```

or full simulator state.

Do not store full state for every case if storage becomes prohibitive.

Support:

```text
--save-full-state
```

and/or configurable sampling fraction.

---

# 45. Benchmark subset

Create a permanent benchmark set.

It must be:

- generated once;
- immutable;
- excluded from training;
- reproducible;
- broad across event families.

Suggested:

```text
benchmark/
    normal/
    kba_shutdown/
    kba_reduction/
    recovery/
    hrm_change/
    maintenance/
    combined/
    stress/
```

Future ML models must be evaluated against same benchmark.

---

# 46. Active-learning compatibility

Design generator so future workflow can request targeted scenarios.

Example:

```text
ML model
   |
   v
high-error operating region
   |
   v
scenario config
   |
   v
generator
   |
   v
new simulator trajectories
```

Therefore generator should support explicit scenario parameter files in addition to random generation.

Example:

```bash
--scenario-file targeted_cases.yaml
```

---

# 47. Initial generation plan

Do not immediately generate millions of cases.

Implement staged generation.

### Stage A — smoke test

```text
10–20 cases
```

All scenario families.

### Stage B — small dataset

```text
100–500 cases
```

Validate schema and ML pipeline.

### Stage C — pilot

```text
1,000–5,000 cases
```

Measure model learning curve.

### Stage D — production

Increase only after learning-curve analysis demonstrates need.

---

# 48. Testing requirements

Write automated tests.

Minimum:

### Unit tests

- scenario sampling;
- event construction;
- history generation;
- deterministic seed;
- configuration validation;
- window generation;
- train/test split;
- serialization.

### Integration tests

- run one real simulator case;
- extract KBA/HRM;
- validate output;
- write trajectory;
- reload trajectory;
- generate windows.

### Reproducibility test

Same seed + same config + same simulator version must generate identical scenario definitions.

Floating-point simulator output may be compared using appropriate tolerance rather than byte equality.

---

# 49. Important failure modes

Handle explicitly:

```text
steady-state failure
solver integration failure
PVT lookup failure
invalid boundary condition
NaN/Inf state
mass-balance failure
invalid pressure
invalid temperature
invalid flow
output serialization failure
worker crash
disk full
duplicate scenario ID
```

One failed case must not corrupt dataset.

---

# 50. Logging

Use repository logging framework if present.

Every case should produce concise status:

```text
[S000123] sampled
[S000123] steady state OK
[S000123] transient simulation started
[S000123] transient simulation completed
[S000123] validation OK
[S000123] trajectory written
```

Failures:

```text
[S000123] REJECTED: mass-balance tolerance exceeded
```

Do not flood logs with every simulator timestep.

---

# 51. Data integrity

After generation:

- verify row counts;
- verify timestamps monotonic;
- verify no duplicate timestamps;
- verify required columns;
- verify units;
- verify no NaN/Inf;
- verify scenario IDs unique;
- verify split isolation;
- verify manifest matches files.

Provide a dataset validation command:

```bash
python -m data_generation validate \
    --dataset data/synthetic
```

---

# 52. Recommended metadata

Every trajectory should carry:

```text
scenario_id
scenario_family
seed
generator_version
simulator_version
pipeline_config_hash
generation_timestamp
simulation_start
event_time
simulation_end
sampling_interval
history_duration
forecast_horizon
```

Scenario parameters should be stored separately or as structured metadata.

---

# 53. Data leakage prevention

Critical.

Never expose future values as inputs.

For prediction at \(t\):

```text
INPUT:
values <= t

TARGET:
values > t
```

Future boundary conditions may be supplied only when explicitly representing a what-if scenario.

For real-time forecasting:

```text
observed history
+
planned/assumed future operational controls
```

must be clearly distinguished.

---

# 54. Two ML task modes

Generator should support two modes.

## Mode A — Forecasting

Input:

```text
observed KBA/HRM history
```

Output:

```textfuture KBA/HRM trajectory
```

## Mode B — What-if

Input:

```textobserved KBA/HRM history
+
hypothetical future operating schedule
```

Output:

```textfuture KBA/HRM trajectory
```

Mode B is essential for project questions involving maintenance/intervention scheduling.

---

# 55. Do not train directly on scenario IDs

Scenario ID is metadata only.

Do not let ML use:

```text
scenario_id
random seed
file name
```

as features.

---

# 56. Normalization metadata

Store training normalization statistics separately.

Generator may calculate:

```text
mean
std
min
max
quantiles
```

for training split only.

Do not calculate normalization statistics using validation/test data.

Recommended output:

```text
metadata/normalization.json
```

---

# 57. Units

Use simulator-native units internally.

Never silently convert.

Dataset metadata must explicitly state units:

```text
pressure: Pa / barg / ...
mass_flow: kg/s / t/h / ...
temperature: K / °C
time: s
```

Use exact units already established by repository.

If conversion is required for ML dataset, make it explicit and tested.

---

# 58. Acceptance criteria

Implementation is complete when:

1. Generator can create deterministic scenarios.
2. Generator starts each case from simulator steady state.
3. Generator creates realistic pre-event histories.
4. Generator supports required event families.
5. Existing simulator runs unchanged as physics engine.
6. KBA/HRM outputs are extracted automatically.
7. Simulation failures are isolated and logged.
8. Physical validation is performed.
9. Dataset is reproducible.
10. Train/validation/test split has scenario-level isolation.
11. ML windows contain no future leakage.
12. Dataset manifest is generated.
13. Generator resumes interrupted jobs.
14. Parallel execution works.
15. Dataset validation command works.
16. Unit/integration tests pass.
17. Small pilot dataset can be generated end-to-end from one command.

---

# 59. Do not implement yet

Agents must NOT prematurely implement:

- PINN;
- LSTM;
- Transformer;
- surrogate training;
- reinforcement learning;
- online DCS ingestion;
- automatic operational control;
- optimizer;
- safety decision logic.

This repository task is **synthetic data generation only**.

The generator must produce clean, well-structured, reproducible data suitable for those future components.

---

# 60. Recommended implementation sequence

```text
Step 1
Inspect simulator APIs
        ↓
Step 2
Create Scenario schema
        ↓
Step 3
Implement deterministic sampler
        ↓
Step 4
Implement pre-event history
        ↓
Step 5
Implement event schedules
        ↓
Step 6
Connect existing steady-state solver
        ↓
Step 7
Connect transient simulator
        ↓
Step 8
Extract KBA/HRM outputs
        ↓
Step 9
Add validation
        ↓
Step 10
Add serialization + manifest
        ↓
Step 11
Add window generation
        ↓
Step 12
Add parallel execution
        ↓
Step 13
Add resume
        ↓
Step 14
Add coverage reports
        ↓
Step 15
Run pilot dataset
```

---

# 61. Final architecture

The intended pipeline is:

```text
                 SCENARIO GENERATOR
                        |
        +---------------+----------------+
        |               |                |
    operating        history           event
    conditions       dynamics          definition
        |               |                |
        +---------------+----------------+
                        |
                        v
              STEADY-STATE SOLVER
                        |
                        v
               INITIAL STATE VECTOR
                        |
                        v
             HIGH-FIDELITY SIMULATOR
                        |
          +-------------+-------------+
          |                           |
          v                           v
   KBA / HRM outputs           full internal state
          |
          v
      validation
          |
          v
     trajectories
          |
          v
     ML windows
          |
          v
    training dataset
```

The generator's job is to make this pipeline **repeatable, scalable, auditable, physically valid, and ML-ready**.

The high-fidelity simulator remains authoritative. Synthetic data quality depends primarily on scenario coverage and realistic temporal histories, not on replacing simulator physics with data-generation approximations.

---
id: REF-DG-INDEX
title: "data_generation/ — Synthetic Training Data Generator (Phase 1 Reference)"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/__init__.py"
  - "data_generation/cli.py"
---

# `data_generation/` — Synthetic Training Data Generator (Phase 1 Reference)

Verified against the live codebase on 2026-11-30. All file paths are relative to the repository root, and `file:line` citations point directly to verified source lines.

---

## 1. Purpose & Two-Phase Architecture

`data_generation/` procedurally synthesizes physically consistent, QA-vetted transient gas-pipeline datasets for training deep-learning surrogate models on the **Inlet (inlet) $\to$ Outlet (outlet)** 450.085 km transmission pipeline.

Dataset creation is strictly decoupled into two phases:

- **Phase 1 — Physics Trajectory Generation (`python -m data_generation generate`, documented in this directory):**
  Samples stratified operating points and conditioning multipliers via 7D Latin Hypercube Sampling (LHS), solves exact steady-state initial mass flow via `engine.steady_state.solve_steady_state`, synthesizes piecewise boundary schedules (pre-event warmup/drift + 8 anomaly/FSM event families), integrates the transient PDE/ODE system in parallel (`engine.run_pipeline_simulation`), applies a 16-check physical/numerical QA firewall, and writes adaptive-timestep Apache Parquet trajectories alongside `manifest.parquet` and `metadata/generation_config.json`.
- **Phase 2 — ML Window Preparation & Analytics (`prepare-ml`, `coverage`, `data_generation/ml_prep/`, `data_generation/analysis/`):**
  Resamples accepted trajectories onto uniform grids, slices lookback/horizon windows, computes derived operational labels, splits scenarios into `train`/`validation`/`test`, and builds QA reports and dashboards. Documented in **[../ml_and_analysis/README.md](../ml_and_analysis/README.md)**.

---

## 2. Complete Module Map (One `.md` per Module)

| Source File | Lines | Responsibility | Reference Doc |
|---|---:|---|---|
| `data_generation/__init__.py` | 23 | Package exports (`SimulationConfig`, `MLPrepConfig`, `load_simulation_config`, `load_ml_prep_config`, `validate_simulation_config`) | [config.md](config.md) |
| `data_generation/__main__.py` | 11 | `python -m data_generation` entry point delegating to `cli.main()` | [cli.md](cli.md) |
| `data_generation/cli.py` | 475 | `argparse` CLI (`generate`, `prepare-ml`, `coverage`, `validate`) and `_sample_scenarios` factory | [cli.md](cli.md) |
| `data_generation/config.py` | 532 | 13 configuration dataclasses, recursive YAML `includes:` loader, `simulation_config.json` bridge, config validation | [config.md](config.md) |
| `data_generation/scenario_configurator.py` | 847 | 8-tab Streamlit UI editing `data_generation/configs/*.yaml` + `configs/simulation_config.json` with live Plotly event previews | [scenario_configurator.md](scenario_configurator.md) |
| `data_generation/simulation/distributions.py` | 185 | 7D LHS (`scipy.stats.qmc`), steady-state flow intersection, uniform/boundary/grid samplers | [distributions.md](distributions.md) |
| `data_generation/simulation/history.py` | 218 | Mandatory steady hold + 7 pre-event dynamic flow patterns (`H1`–`H7`) | [history.md](history.md) |
| `data_generation/simulation/events.py` | 687 | `EventDefinition`, 8 event families (`E1`–`E8`), 4-state continuous stochastic FSM, `event_to_schedule` | [events.md](events.md) |
| `data_generation/simulation/scenario.py` | 118 | `Scenario` dataclass (18 fields), `to_dict` / `from_dict` serialization | [scenario.md](scenario.md) |
| `data_generation/simulation/runner.py` | 352 | `SimulationResult`, logistic S-curve `make_absolute_bc`, boundary schedule routing, `pt.run_pipeline_simulation` adapter | [runner.md](runner.md) |
| `data_generation/simulation/parallel.py` | 142 | `mp.Pool(maxtasksperchild=50)` orchestrator, `_worker_run`, implicit manifest-based resume | [parallel.md](parallel.md) |
| `data_generation/simulation/validation.py` | 375 | `ValidationResult` and 16 physical/numerical QA firewall checks (including first-30-min ringing/TV & steady-hold drift) | [validation.md](validation.md) |
| `data_generation/simulation/manifest.py` | 190 | `ManifestManager` (24-column `manifest.parquet` ledger, 50-row buffered flush) and `compute_config_hash` (MD5) | [manifest.md](manifest.md) |
| `data_generation/simulation/serialization.py` | 74 | `save_trajectory` (Parquet + `b"scenario"` schema header) and `save_metadata` (`generation_config.json`) | [serialization.md](serialization.md) |
| `data_generation/tests/*.py` | 486 | 7 pytest modules (14 tests) covering config, sampling, history, events, validation, mocked runner, and windowing | [tests.md](tests.md) |

*(Note: `data_generation/simulation/__init__.py` is an empty 0-byte package marker.)*

---

## 3. End-to-End Phase-1 Pipeline Flow

```mermaid
flowchart TD
    CLI["CLI: python -m data_generation generate<br/>--config simulation.yaml --output DIR --n-scenarios N --seed S --workers W"]
    CFG["config.py: load_simulation_config + validate_simulation_config<br/>Merges YAML includes (envelope, events, validation, windows)<br/>+ configs/simulation_config.json (PVT & elevation re-rooted)"]
    META1["cli.py + serialization.py + manifest.py:<br/>Strip 18 BC keys from JSON copy -> save DIR/metadata/generation_config.json<br/>compute_config_hash (MD5) -> init ManifestManager"]
    LHS["distributions.py: generate_lhs_operating_points(10*N, seed=S)<br/>7D QMC LHS: (p_in, p_out, T_in, T_out, roughness_mult, kc_mult, inlet_drift)"]
    SS{"cli.py: solve_steady_state<br/>(fixed_mass_flow=False)"}
    SCHED["cli.py + history.py + events.py + scenario.py:<br/>Draw s_seed from master RNG -> s_rng<br/>Sample class A/B, family (E1-E8), pattern (H1-H7)<br/>generate_history + generate_event + event_to_schedule -> Scenario S000000.."]
    DRY{"--dry-run?"}
    POOL["parallel.py: run_parallel<br/>Skip scenario_ids with status=='ACCEPTED' in manifest.parquet<br/>mp.Pool(processes=W, maxtasksperchild=50).imap_unordered(chunksize=1)"]
    RUN["runner.py: run_single_scenario<br/>build_boundary_conditions -> make_absolute_bc (logistic S-curve)<br/>engine.run_pipeline_simulation -> sync solved IC -> SimulationResult"]
    VAL{"validation.py: validate_result<br/>16 QA Firewall Checks"}
    ACC["serialization.py: save_trajectory<br/>DIR/trajectories/SXXXXXX.parquet<br/>(11 cols, or 2*n_nodes+10 cols with --save-full-state)"]
    REJ["If sim SUCCESS: save_trajectory<br/>DIR/rejected/trajectories/SXXXXXX.parquet<br/>(Skipped if solver raised Exception)"]
    MAN["manifest.py: ManifestManager.append<br/>Flush every 50 records + finally flush -> DIR/manifest.parquet"]
    META2["cli.py: Update generation_time_seconds<br/>in DIR/metadata/generation_config.json"]

    CLI --> CFG --> META1 --> LHS --> SS
    SS -- "RuntimeError (infeasible ΔP)" --> LHS
    SS -- "Converged m_dot" --> SCHED
    SCHED -- "accepted < N" --> LHS
    SCHED -- "accepted == N" --> DRY
    DRY -- "Yes" --> EXIT["Print first 3 scenarios & exit"]
    DRY -- "No" --> POOL --> RUN --> VAL
    VAL -- "ACCEPTED" --> ACC --> MAN
    VAL -- "REJECTED" --> REJ --> MAN
    MAN --> META2
```

---

## 4. Output Directory Layout & File Formats

```text
<output_dir>/
├── metadata/
│   ├── generation_config.json          # {generation_time_seconds, generator_config, simulator_config}
│   └── coverage.json                   # Written by `python -m data_generation coverage --dataset <output_dir>`
├── manifest.parquet                    # 24-column scenario ledger (fastparquet read / pyarrow write)
├── trajectories/
│   ├── S000000.parquet                 # ACCEPTED adaptive-step trajectory + b"scenario" JSON schema header
│   └── ...
├── rejected/
│   └── trajectories/
│       ├── S000003.parquet             # REJECTED trajectory (only written when solver status == "SUCCESS")
│       └── ...
└── ml_ready/                           # Default output of Phase-2 `prepare-ml` (see docs/ml_and_analysis/)
```

All dataset values are strictly in **SI units**: absolute pressure in $\text{Pa}$, temperature in $\text{K}$, mass flow in $\text{kg/s}$, linepack in $\text{kg}$, and simulation timestamps in $\text{s}$ (note: internal schedule dicts inside `Scenario` store `times_hr` and `transition_time` in **hours**). Full column schemas are in [serialization.md](serialization.md) and [manifest.md](manifest.md).

---

## 5. Quickstart Commands (Verified)

```bash
# 1. Run Phase-1 unit test suite (14 passed)
./venv/bin/python -m pytest data_generation/tests -v

# 2. Dry-run scenario sampling (verifies configs, lookup tables, and steady-state solver)
./venv/bin/python -m data_generation generate \
  --config data_generation/configs/simulation.yaml \
  --output /tmp/test_dg \
  --n-scenarios 5 \
  --seed 42 \
  --dry-run

# 3. Full parallel Phase-1 generation with 2D spatial profiles + Phase-2 ML windowing
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
./venv/bin/python -m data_generation generate \
  --config data_generation/configs/simulation.yaml \
  --output dataset_output \
  --n-scenarios 100 \
  --workers 8 \
  --seed 42 \
  --save-full-state \
  --overwrite

./venv/bin/python -m data_generation validate --dataset dataset_output
./venv/bin/python -m data_generation coverage --dataset dataset_output
./venv/bin/python -m data_generation prepare-ml \
  --dataset dataset_output \
  --config data_generation/configs/ml_prep.yaml \
  --output dataset_output_ml

# 4. Launch interactive Streamlit parameter configurator
./venv/bin/streamlit run data_generation/scenario_configurator.py
```

---

## 6. High-Priority Cross-Cutting Gotchas (Verified Against Code)

> [!CAUTION]
> Review these seven behaviors before modifying configs, interpreting labels, or training models on generated trajectories:

1. **`maintenance_intervention` (~15.4% of dataset) never executes its event (`runner.py:165-180`):**
   `build_boundary_conditions` checks `"inlet" in family`, `"outlet" in family`, or `"combined" in family`. Because `"maintenance_intervention"` matches none of those substrings (and `is_dual` is `False`), **both boundaries receive `pre_event_schedule`**, completely ignoring `event_schedule` even though `event_schedule_json` in `manifest.parquet` records a maintenance ramp/hold/recovery! Details: [runner.md](runner.md#4-build_boundary_conditions-runnerpy147-203).
2. **`inlet_shutdown` steps discontinuously in 0 s and clamps to 20 kg/s (`events.py:367, 646`):**
   `inlet_shutdown` clamps `target_value: 0.1` to `envelope.inlet_flow_kg_s.min = 20.0 kg/s`, and its 2-point `fsm_times_hr` causes `build_sched` to emit `transition_time: [0.0, 0.0, 0.0, 0.0]`, producing a hard instantaneous step at $t_{\text{event}} + r$ rather than a ramp. Details: [events.md](events.md#7-known-bugs--edge-cases).
3. **Hardcoded 1.0-hour ramp ceiling overrides `events.yaml` (`events.py:339`):**
   `abs_max_ramp = min(1.0, (t_end_hr - event_time_hr) * 0.5)` silently clamps all multi-hour `min_ramp_hr` / `max_ramp_hr` settings in `events.yaml` (e.g. `4–24 h`, `1–12 h`, `3–6 h`) down to `1.0 h`. Also, `events.ramp_minutes` is never used. Details: [events.md](events.md#global-ramp-duration-cap-eventspy339).
4. **`--save-full-state` CLI flag overwrites `simulation.yaml` (`cli.py:242`, `config.py:371`):**
   `load_simulation_config` ignores `save_full_state: true` in `simulation.yaml`, and `cmd_generate` unconditionally sets `config.save_full_state = args.save_full_state`. Always pass `--save-full-state` on the CLI if spatial `P_node_*` / `F_seg_*` columns are required (`T_node_*` is never written because `engine` omits `"temperatures"`). Details: [cli.md](cli.md), [serialization.md](serialization.md).
5. **Dead CLI flags, implicit resume, & missing `fastparquet` (`cli.py:407-424`, `parallel.py:91`, `manifest.py:48`):**
   `--resume`, `--max-failures`, and `--scenario-file` are parsed and ignored. Resume is always active via `manifest.is_completed` — **however**, `ManifestManager._load()` hardcodes `engine="fastparquet"`, which is absent from `requirements.txt` and `./venv`, so `validate`, `coverage`, and resuming `generate` on an existing `manifest.parquet` raise `ImportError` until `fastparquet` is installed (fresh `generate --overwrite` and `prepare-ml` use `pyarrow` and succeed). Also, changing `--n-scenarios` changes the entire $10N$ LHS grid, invalidating scenario ID correspondence. Details: [cli.md](cli.md), [parallel.md](parallel.md), [manifest.md](manifest.md).
6. **`inlet_drift_kg_s` is sampled and saved, but disabled in the physics call (`runner.py:281-285`):**
   `run_single_scenario` passes `drift_info={'enabled': False, 'value': scenario.inlet_drift_kg_s, 'policy': 'inlet'}`, so the `inlet_drift_kg_s` column in trajectories has no causal effect on simulated pressures or flows. Details: [runner.md](runner.md#7-known-bugs--gotchas).
7. **Zero-width LHS bounds crash `scipy.stats.qmc.scale` (`distributions.py:136`):**
   Setting `min == max` on any of the 7 LHS variables (`p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`, `roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`) — including omitting `parameter_sweep:` from YAML — raises `ValueError: Bounds are not consistent 'l_bounds' < 'u_bounds'`. Details: [distributions.md](distributions.md#4-edge-cases-bugs--gotchas).

---

## 7. Related Documentation

- Physics Engine (`engine/`): [../engine/README.md](../engine/README.md)
- Phase-2 ML Windowing & Analysis (`ml_prep/`, `analysis/`): [../ml_and_analysis/README.md](../ml_and_analysis/README.md)
- Root Test Suite (`tests/`): [../testing/README.md](../testing/README.md)
- Repository Configs, Data & Shell Scripts: [../repository/configs.md](../repository/configs.md), [../repository/top_level_scripts.md](../repository/top_level_scripts.md)

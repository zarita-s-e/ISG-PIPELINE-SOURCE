---
id: REF-DG-CLI
title: "data_generation/cli.py and data_generation/__main__.py"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation CLI"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/cli.py"
  - "data_generation/__main__.py"
---

# `data_generation/cli.py` and `data_generation/__main__.py`

Verified against `data_generation/cli.py` (475 lines) and `data_generation/__main__.py` (11 lines). All paths are relative to the repository root.

---

## 1. Overview & Entry Points

`data_generation/cli.py` is the command-line entry point and Phase-1 scenario factory for the synthetic pipeline dataset generator. It provides:

1. **`main()`** (`cli.py:382`) — `argparse` router exposing four subcommands: `generate`, `prepare-ml`, `coverage`, and `validate`.
2. **`_sample_scenarios(...)`** (`cli.py:39`) — deterministic procedural generator that combines 7-dimensional Latin Hypercube Sampling (LHS), steady-state physics feasibility filtering (`engine.steady_state.solve_steady_state`), pre-event history generation, and transient event synthesis into `Scenario` objects.
3. **`cmd_generate(args)`** (`cli.py:230`) — Phase-1 end-to-end orchestrator (config bootstrap, metadata archival, MD5 hashing, manifest initialization, scenario sampling, multiprocessing simulation, timing update).
4. **`cmd_prepare_ml(args)`** (`cli.py:330`), **`cmd_coverage(args)`** (`cli.py:345`), **`cmd_validate(args)`** (`cli.py:358`) — Phase-2 and diagnostic handlers.

`data_generation/__main__.py` (`__main__.py:7-11`) delegates `python -m data_generation` directly to `cli.main()`:

```python
from .cli import main

if __name__ == "__main__":
    main()
```

You can invoke the CLI either as `python -m data_generation <subcommand>` or `python -m data_generation.cli <subcommand>` (used in `run_pipeline.sh`). Always run from the repository root because `cli.py:71` and `cli.py:258` resolve paths via `Path(__file__).parent.parent`.

---

## 2. Subcommands & Complete CLI Flag Reference

### 2.1 `generate` (`cli.py:390-427` → `cmd_generate` at `cli.py:230`)

Generates raw continuous physics trajectories (Phase 1).

| Flag | Type | Required | Default | Wired in Code? | Behavior & Citation |
|---|---|---|---|---|---|
| `--config` | `str` | **Yes** | — | Yes | Path to root simulation YAML (typically `data_generation/configs/simulation.yaml`). Loaded twice: via `load_simulation_config(args.config)` (`cli.py:241`) and `_load_yaml_with_includes(Path(args.config))` (`cli.py:257`). |
| `--output` | `str` | **Yes** | — | Yes | Target dataset directory (`cli.py:245`). Created with `mkdir(parents=True, exist_ok=True)` (`cli.py:251`). |
| `--n-scenarios` | `int` | No | `100` | Yes | Number of physically viable steady-state scenarios to sample (`cli.py:308`). LHS draws a $10 \times N$ surplus pool (`cli.py:90`). |
| `--seed` | `int` | No | `42` | Yes | Master integer seed passed to both `np.random.default_rng(seed)` (`cli.py:49`) and `generate_lhs_operating_points(..., seed=seed)` (`cli.py:90`). |
| `--workers` | `int` | No | `1` | Yes | Number of worker processes passed to `run_parallel(..., args.workers)` (`cli.py:319` → `mp.Pool(processes=n_workers)` in `parallel.py:106`). |
| `--dry-run` | `bool` (`store_true`) | No | `False` | Yes | Samples all scenarios (including steady-state solves), prints total count and the first 3 (`scenario_id: scenario_family \| history_pattern`), and returns early (`cli.py:310-315`) without running transient simulations. **Still creates `--output` and writes `metadata/generation_config.json`** (`cli.py:251, 296`). |
| `--resume` | `bool` (`store_true`) | No | `False` | **No (Dead)** | Parsed at `cli.py:407-409` and **never read**. Resume is unconditionally active inside `run_parallel` via `manifest.is_completed(s.scenario_id)` (`parallel.py:91-93`). |
| `--scenario-family` | `str` | No | `None` | Yes | Overrides `config.events.weights` with `families = [args.scenario_family]`, `family_weights = [1.0]` (`cli.py:55-57`). Not validated upfront; an invalid family name raises `ValueError` inside `generate_event` (`events.py:601`). |
| `--max-failures` | `int` | No | `0` | **No (Dead)** | Parsed at `cli.py:413-418` and **never read** anywhere in `cli.py` or `parallel.py`. |
| `--overwrite` | `bool` (`store_true`) | No | `False` | Yes | If `output_dir.exists()`, deletes the entire directory tree via `shutil.rmtree(output_dir)` before recreating it (`cli.py:246-251`). |
| `--scenario-file` | `str` | No | `None` | **No (Dead)** | Parsed at `cli.py:422-424` and **never read**. Scenarios are always procedurally sampled via `_sample_scenarios`. |
| `--save-full-state` | `bool` (`store_true`) | No | `False` | Yes | Unconditionally overwrites `config.save_full_state = args.save_full_state` (`cli.py:242`). When passed, saves `P_node_i` and `F_seg_i` 2D spatial profiles to Parquet (`runner.py:322-324`, `serialization.py:46-54`). **Warning:** omitting this flag forces `save_full_state = False` even if `simulation.yaml` sets `save_full_state: true`. |

### 2.2 `prepare-ml` (`cli.py:429-446` → `cmd_prepare_ml` at `cli.py:330`)

Formats raw Phase-1 trajectories into resampled sliding-window ML datasets (Phase 2). Detailed implementation is in [../ml_and_analysis/README.md](../ml_and_analysis/README.md).

| Flag | Type | Required | Default | Behavior & Citation |
|---|---|---|---|---|
| `--dataset` | `str` | **Yes** | — | Raw simulation dataset directory containing `manifest.parquet` and `trajectories/` (`cli.py:337`). |
| `--config` | `str` | **Yes** | — | ML-prep YAML path, e.g. `data_generation/configs/ml_prep.yaml`. Loaded via `load_ml_prep_config` (`cli.py:336`). |
| `--output` | `str` | No | `<dataset>/ml_ready` | Output directory (`Path(args.output) if args.output else data_dir / "ml_ready"`, `cli.py:338`). |
| `--seed` | `int` | No | `42` | Random seed passed to `run_prepare_ml(data_dir, output_dir, config, args.seed)` for train/validation/test scenario splitting (`cli.py:340`). |

### 2.3 `coverage` (`cli.py:449-452` → `cmd_coverage` at `cli.py:345`)

Computes summary statistics over `manifest.parquet`.

| Flag | Type | Required | Default | Behavior & Citation |
|---|---|---|---|---|
| `--dataset` | `str` | **Yes** | — | Instantiates `ManifestManager(Path(args.dataset))`, calls `compute_coverage_report(manifest)` (`ml_prep/coverage.py`), saves JSON to `<dataset>/metadata/coverage.json`, and pretty-prints the dict (`cli.py:347-355`). |

### 2.4 `validate` (`cli.py:455-458` → `cmd_validate` at `cli.py:358`)

Performs a lightweight manifest and file-existence check on an existing dataset.

| Flag | Type | Required | Default | Behavior & Citation |
|---|---|---|---|---|
| `--dataset` | `str` | **Yes** | — | Loads `manifest._load()`, prints total / `ACCEPTED` / `REJECTED` row counts, checks whether every `output_path` in the manifest exists on disk (resolving relative paths against `output_dir`), and prints `Missing parquet files: <N>` (`cli.py:360-380`). |

> [!WARNING]
> **Missing `fastparquet` dependency (`manifest.py:48`):** Both `coverage` and `validate` (as well as resuming `generate` into a folder that already has `manifest.parquet`) call `ManifestManager._load()`, which hardcodes `pd.read_parquet(..., engine="fastparquet")`. Because `fastparquet` is **not** in `requirements.txt` or `./venv`, `coverage` and `validate` raise `ImportError: Import fastparquet failed` unless `fastparquet` is installed into the environment (`prepare-ml` is unaffected because it reads `manifest.parquet` via default `pyarrow`).
>
> Furthermore, `cmd_validate` does **not** open Parquet trajectory files or re-evaluate `validate_result()`. If a simulation crashed (`sim_result.status == "FAILED"`), `_worker_run` does not write a `.parquet` file (`parallel.py:71-72`), yet `run_parallel` still records `rejected/trajectories/SXXXXXX.parquet` as `output_path` (`parallel.py:132-140`), which `cmd_validate` counts as a missing file. Finally, `cmd_validate` always exits with code `0` even when `missing_files > 0`.

---

## 3. Function Reference & Algorithms

### 3.1 `_sample_scenarios(config, n_scenarios, seed, args=None)` (`cli.py:39-227`)

```python
def _sample_scenarios(
    config: SimulationConfig,
    n_scenarios: int,
    seed: int,
    args: argparse.Namespace = None,
) -> list[Scenario]:
```

#### Parameters

| Name | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `config` | `SimulationConfig` | SI / min | — | Validated Phase-1 configuration object from `load_simulation_config`. |
| `n_scenarios` | `int` | count | — | Target number of viable scenarios to construct. |
| `seed` | `int` | — | — | Master seed controlling both LHS stratification and per-scenario child RNG seeds. |
| `args` | `argparse.Namespace` | — | `None` | CLI namespace. **Must not actually be `None`**, because `cli.py:55` accesses `args.scenario_family` unconditionally (`AttributeError` if `args is None`). |

#### Returns

- `list[Scenario]` — List of up to `n_scenarios` deterministic `Scenario` objects with dense sequential IDs `"S000000"`, `"S000001"`, …. May contain fewer than `n_scenarios` elements (printing a `WARNING` at `cli.py:224-225`) if fewer than `n_scenarios` out of `10 * n_scenarios` LHS candidates converge in steady state.

#### Step-by-Step Algorithm

1. **Master RNG & Categorical Weights (`cli.py:49-63`):**
   - Initializes `rng = np.random.default_rng(seed)`.
   - Sets `families` / `family_weights` to `[args.scenario_family]` / `[1.0]` if `--scenario-family` is set, otherwise `config.events.weights` keys/values.
   - Sets `patterns` / `pattern_weights` from `config.history.patterns`.
2. **Steady-State Physics Bootstrap (`cli.py:71-86`):**
   - Resolves `pvt_path = project_root / config.simulator.pvt_file` and `elev_path = project_root / config.simulator.elevation_file` (since `config.simulator.*_file` are already absolute strings under `project_root`, Python's `Path / abs_str` evaluates to the absolute path).
   - Builds `PipelineConfig(length, diameter, roughness, n_nodes, elevation_change=0.0)` and loads `pipeline_config.dz_array = load_elevation_profile(...)`.
   - Builds `FluidConfig(name=fluid_name, viscosity=None)` and interpolators `rho_func, drho_dp_func, viscosity_func = create_property_functions_from_npz(...)`.
3. **Surplus 7D LHS Draw (`cli.py:90`):**
   - Calls `generate_lhs_operating_points(n_scenarios * 10, config.envelope, config.parameter_sweep, seed=seed)` to pre-sample $10 N$ candidates in 7 dimensions: `(p_inlet, p_outlet, T_inlet, T_outlet, roughness_multiplier, kc_multiplier, inlet_drift_kg_s)`.
4. **Candidate Acceptance Loop (`cli.py:95-222`):**
   While `accepted_scenarios < n_scenarios` and `i < 10 * n_scenarios`:
   - Assigns `scenario_id = f"S{accepted_scenarios:06d}"`.
   - Draws an isolated child seed from the master RNG:
     $$s_{\text{seed}} \sim \mathcal{U}\{0, 2^{32} - 2\} \quad (\text{via } \texttt{rng.integers(0, 2**32 - 1)})$$
     and creates `s_rng = np.random.default_rng(s_seed)` (`cli.py:99-100`). Note that `rng` advances **even if candidate `i` later fails steady-state solving**.
   - Samples `scenario_class = "A"` with probability `config.class_a_ratio`, else `"B"`, then draws `family` and `pattern` using `s_rng.choice` (`cli.py:103-105`).
   - Computes warmup hold in hours: $t_{\text{hold,hr}} = \text{steady\_hold.duration\_minutes} / 60$ (`cli.py:108`).
   - **Class / FSM overrides (`cli.py:110-120`):**
     - If `family == "fsm_continuous"`: forces `scenario_class = "A"`, `pattern = "fsm_continuous"`, and draws $t_{\text{dyn,hr}} \in \text{history.duration\_minutes} / 60$.
     - Else if `scenario_class == "A"`: forces $t_{\text{dyn,hr}} = 0.0$ and `pattern = "stable"`.
     - Else (`scenario_class == "B"`): draws $t_{\text{dyn,hr}} \in \text{history.duration\_minutes} / 60$.
   - Computes event onset $t_{\text{pre,hr}} = t_{\text{hold,hr}} + t_{\text{dyn,hr}}$ (`cli.py:121`).
   - **Steady-State Feasibility Solve (`cli.py:143-161`):**
     - Constructs `friction_func` with the candidate's `roughness_multiplier` (`use_cache=False`).
     - Calls `solve_steady_state(pipeline_config, fluid_config, op, rho_func, friction_func, fixed_mass_flow=False)` to solve for equilibrium mass flow $\dot{m}_0$ given $(P_{\text{in}}, P_{\text{out}}, T_{\text{in}}, T_{\text{out}}, \varepsilon \cdot m_r)$.
     - If `solve_steady_state` raises `RuntimeError` (e.g. adverse pressure gradient where $P_{\text{in}}$ cannot overcome elevation + $P_{\text{out}}$), increments `i += 1` and `continue`s without incrementing `accepted_scenarios`.
   - **Schedule Synthesis (`cli.py:165-195`):**
     - Computes intersection bounds `steady_state_bounds = _get_steady_state_flow_bounds(config.envelope)`.
     - Calls `generate_history(s_rng, pattern, dyn_hist_dur_hr, steady_hold_dur_hr, ic["mass_flow"], steady_state_bounds)` → `pre_sched`.
     - Calls `generate_event(s_rng, family, ic["mass_flow"], config.envelope, total_pre_incident_hr, sim_end / 3600.0, parameters=config.events.parameters)` → `event_to_schedule(event, sim_end / 3600.0)` → `event_sched`.
   - Instantiates `Scenario(...)` (`cli.py:198-218`), converting durations to seconds (`* 3600.0`) and setting `post_event_schedule=event_sched` as a placeholder. Appends to `scenarios` and increments both `accepted_scenarios` and `i`.

---

### 3.2 `cmd_generate(args)` (`cli.py:230-327`)

Step-by-step execution sequence:

1. Loads `config = load_simulation_config(args.config)`, overwrites `config.save_full_state = args.save_full_state`, and calls `validate_simulation_config(config)` (`cli.py:241-243`).
2. Handles `--overwrite` (`shutil.rmtree`) and creates `output_dir` (`cli.py:245-251`).
3. Loads raw merged YAML (`_load_yaml_with_includes`) and raw simulator JSON (`configs/simulation_config.json` by default), **strips 18 boundary-condition keys** from the simulator JSON copy (`cli.py:267-287`):
   `mass_flow`, `p_inlet`, `p_outlet`, `T_inlet`, `T_outlet`, `bc_mode`, `inlet_times_hr`, `inlet_abs_values`, `inlet_transition`, `outlet_times_hr`, `outlet_abs_values`, `outlet_transition`, `inlet_file`, `outlet_file`, `tm_file`, `ss_file`, `ss_matching_data`.
4. Writes initial `<output>/metadata/generation_config.json` with `"generation_time_seconds": None` via `save_metadata` (`cli.py:289-296`) and computes `config_hash = compute_config_hash(full_metadata)` (`cli.py:297`). Note: `config_hash` is always computed while `generation_time_seconds` is `None`, so timing never perturbs the MD5 hash.
5. Initializes `ManifestManager(output_dir, generator_version="1.0.0", simulator_version="PipeTwin_4.1", config_hash=config_hash)` (`cli.py:300-305`).
6. Calls `_sample_scenarios(config, args.n_scenarios, args.seed, args)` (`cli.py:308`). If `args.dry_run`, prints summary and returns (`cli.py:310-315`).
7. Calls `run_parallel(scenarios, config, manifest, output_dir, args.workers)` (`cli.py:319`).
8. Updates `full_metadata["generation_time_seconds"] = end_time - start_time` and re-saves `metadata/generation_config.json` (`cli.py:325-327`).

---

## 4. Reproducibility & Seed Hierarchy

```mermaid
flowchart LR
    S["--seed (default 42)"] --> LHS["scipy.stats.qmc.LatinHypercube(d=7, seed=seed)<br/>10 * n_scenarios points"]
    S --> MRNG["Master RNG: np.random.default_rng(seed)"]
    MRNG -->|"per candidate i (incl. SS failures)"| SSEED["s_seed = rng.integers(0, 2^32 - 1)"]
    SSEED --> SRNG["Scenario RNG: np.random.default_rng(s_seed)"]
    SRNG --> C["scenario_class, family, pattern, dyn_hist_dur"]
    SRNG --> H["generate_history(s_rng, ...)"]
    SRNG --> E["generate_event(s_rng, ...)"]
```

- **Worker-count invariance:** Because `_sample_scenarios` runs entirely in the parent process before `mp.Pool` is spawned, `--workers 1` and `--workers 16` produce **bit-identical** `Scenario` definitions and trajectories. Only the row arrival order in `manifest.parquet` differs (`imap_unordered`).
- **`--n-scenarios` sensitivity:** Because `LatinHypercube(d=7, seed=seed).random(n=10 * n_scenarios)` stratifies $[0, 1]^7$ into $10 N$ intervals, changing `--n-scenarios` changes **every** LHS sample — `S000000` with `--n-scenarios 10` is **not** the same scenario as `S000000` with `--n-scenarios 100`. Do not resume a dataset with a different `--n-scenarios`.

---

## 5. Worked Usage Examples (Verified)

```bash
# 1. Inspect CLI options
./venv/bin/python -m data_generation generate --help

# 2. Dry-run 5 scenarios (verifies YAML+JSON config, PVT/elevation tables, and steady-state solver)
./venv/bin/python -m data_generation generate \
  --config data_generation/configs/simulation.yaml \
  --output /tmp/dg_demo \
  --n-scenarios 5 \
  --seed 42 \
  --dry-run

# 3. Generate 20 full-state scenarios across 4 workers, then validate & compute coverage
./venv/bin/python -m data_generation generate \
  --config data_generation/configs/simulation.yaml \
  --output /tmp/dg_demo \
  --n-scenarios 20 \
  --workers 4 \
  --seed 42 \
  --save-full-state \
  --overwrite

./venv/bin/python -m data_generation validate --dataset /tmp/dg_demo
./venv/bin/python -m data_generation coverage --dataset /tmp/dg_demo
```

Verified output from dry-run (`--n-scenarios 5 --seed 42` with shipped `simulation.yaml`):
```text
DRY RUN: Sampled 5 scenarios.
First 3 scenarios:
  S000000: maintenance_intervention | recovery_before_event
  S000001: maintenance_intervention | recovery_before_event
  S000002: inlet_shutdown | slow_drift
```

---

## 6. Edge Cases, Bugs & Gotchas

1. **`--save-full-state` clobbers YAML (`cli.py:242`):** `config.save_full_state = args.save_full_state` runs unconditionally. Even though `data_generation/configs/simulation.yaml` sets `save_full_state: true`, omitting `--save-full-state` on the command line disables full-state output. Also, `archived generator_config` in `generation_config.json` records the raw YAML dict (`save_full_state: true`), not the effective runtime flag!
2. **Three dead CLI flags (`cli.py:407-424`):** `--resume`, `--max-failures`, and `--scenario-file` are accepted by `argparse` (and used in `run_generation_full.sh`) but have zero effect in code.
3. **Derived `mass_flow` is not filtered against flow envelope (`cli.py:156-157`):** `solve_steady_state` computes `ic["mass_flow"]` purely from $(P_{\text{in}}, P_{\text{out}}, T_{\text{in}}, T_{\text{out}}, \text{roughness})$. In our verified 5-scenario dry run, the solved steady-state mass flows included `280.17 kg/s` and `163.98 kg/s`, well above `envelope.inlet_flow_kg_s.max = 140.0` and `outlet_flow_kg_s.max = 119.0`. Those scenarios are still accepted unless they violate `validation.flow_max_absolute_kg_s` (`500.0 kg/s`) or cause downstream schedule jump rejections!
4. **Serial steady-state bottleneck in parent process (`cli.py:95-161`):** Steady-state initialization runs single-threaded in `_sample_scenarios` before worker pool creation, printing `✓ Steady-state solved: ...` from `engine/steady_state.py` to stdout for every candidate.
5. **`args=None` default bug (`cli.py:39, 55`):** `_sample_scenarios` declares `args=None`, but `if args.scenario_family:` raises `AttributeError` when called programmatically without passing an object with `.scenario_family`.
6. **Redundant imports (`cli.py:70, 88`):** `import os` (unused) and a duplicate `from .simulation.distributions import generate_lhs_operating_points` appear inside `_sample_scenarios`.

---

## 7. Cross-Links

- Configuration loading & validation: [config.md](config.md)
- LHS & envelope bounds: [distributions.md](distributions.md)
- Pre-event history schedules: [history.md](history.md)
- Transient event synthesis: [events.md](events.md)
- Worker pool & implicit resume: [parallel.md](parallel.md)
- Manifest & metadata persistence: [manifest.md](manifest.md), [serialization.md](serialization.md)
- Phase 2 (`prepare-ml`, `coverage`): [../ml_and_analysis/README.md](../ml_and_analysis/README.md)

---
id: REF-DG-PARALLEL
title: "data_generation/simulation/parallel.py"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Parallel"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/simulation/parallel.py"
---

# `data_generation/simulation/parallel.py`

Verified against `data_generation/simulation/parallel.py` (142 lines).

---

## 1. Overview

`data_generation/simulation/parallel.py` orchestrates CPU-bound transient pipeline simulations across multiple OS processes using Python's `multiprocessing.Pool`. Its design isolates all heavy NumPy/SciPy arrays inside worker processes (writing `.parquet` files directly from workers and returning only lightweight metadata over IPC) while keeping `manifest.parquet` writes strictly single-threaded in the parent process.

---

## 2. Function Reference

### 2.1 `_worker_init()` (`parallel.py:27-34`)

```python
def _worker_init() -> None:
```

Pool worker initializer passed to `mp.Pool(..., initializer=_worker_init)`. Currently a **no-op (`pass`)**.

> [!TIP]
> As noted in `_worker_init`'s own docstring (`lines 29-33`), C libraries (`OpenBLAS`, `MKL`, `OMP`) are **not** throttled here. When running `--workers N` on high-core-count servers, export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` in your shell to prevent thread oversubscription.

---

### 2.2 `_worker_run(args)` (`parallel.py:37-75`)

```python
def _worker_run(
    args: Tuple[Scenario, SimulationConfig, Path]
) -> Tuple[Scenario, ValidationResult, Dict[str, Any]]:
```

#### Parameters & Return Value

| Item | Type | Meaning |
|---|---|---|
| `args[0]` (`scenario`) | `Scenario` | Scenario definition pickled from the parent process. |
| `args[1]` (`config`) | `SimulationConfig` | Phase-1 simulation & validation configuration. |
| `args[2]` (`output_dir`) | `Path` | Root dataset output directory. |
| **Returns `[0]`** | `Scenario` | Scenario object (with `initial_conditions` updated in-place by `run_single_scenario`). |
| **Returns `[1]`** | `ValidationResult` | `status` (`"ACCEPTED"` / `"REJECTED"`), `reason`, and 16-check boolean `checks` dict. |
| **Returns `[2]`** | `Dict[str, Any]` | Execution telemetry: `{"generation_time_s": float, "timestamp": str (ISO-8601), "hostname": str, "worker_pid": int}`. |

#### Step-by-Step Execution

1. **Simulate (`lines 48-51`):** Times `sim_result = run_single_scenario(scenario, config)` using `time.time()`.
2. **Collect Telemetry (`lines 53-58`):** Records wall-clock `generation_time_s`, local `datetime.datetime.now().isoformat()`, `socket.gethostname()`, and `os.getpid()`.
3. **Validate (`line 61`):** Evaluates `val_result = validate_result(sim_result, scenario, config)`.
4. **Route & Serialize Trajectory (`lines 64-72`):**
   - If `val_result.status == "ACCEPTED"`: `out_path = output_dir / "trajectories" / f"{scenario.scenario_id}.parquet"`.
   - Else (`"REJECTED"`): `out_path = output_dir / "rejected" / "trajectories" / f"{scenario.scenario_id}.parquet"`.
   - **Conditional write (`lines 71-72`):** Calls `save_trajectory(sim_result, scenario, out_path)` **only if `sim_result.status == "SUCCESS"`** (if the solver raised an exception, `sim_result.times` is `None`, so no Parquet file is created).
5. **Strip Arrays Before IPC (`line 75`):** Discards `sim_result` so multi-megabyte spatial arrays are never pickled back over the `multiprocessing` pipe.

---

### 2.3 `run_parallel(...)` (`parallel.py:78-142`)

```python
def run_parallel(
    scenarios: List[Scenario],
    config: SimulationConfig,
    manifest: ManifestManager,
    output_dir: Path,
    n_workers: int,
) -> None:
```

#### Parameters

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `scenarios` | `List[Scenario]` | — | — | Full list of scenarios produced by `cli._sample_scenarios`. |
| `config` | `SimulationConfig` | — | — | Phase-1 configuration. |
| `manifest` | `ManifestManager` | — | — | Ledger instance managing `<output_dir>/manifest.parquet`. |
| `output_dir` | `Path` | — | — | Root dataset directory. |
| `n_workers` | `int` | processes | — | Process count passed to `mp.Pool(processes=n_workers)` (`args.workers` from CLI). |

#### Step-by-Step Orchestration

```mermaid
sequenceDiagram
    participant P as Parent (run_parallel)
    participant M as ManifestManager
    participant W as mp.Pool Worker (_worker_run)
    P->>M: filter [s for s in scenarios if not is_completed(s.scenario_id)]
    alt pending_scenarios is empty
        P-->>P: print "All scenarios already completed." & return
    end
    P->>W: mp.Pool(processes=n_workers, maxtasksperchild=50)<br/>imap_unordered(_worker_run, worker_args, chunksize=1)
    loop as each worker finishes
        W->>W: run_single_scenario -> validate_result -> save_trajectory (if SUCCESS)
        W-->>P: (scenario, val_result, metadata)
        P->>P: print "[k/total] Completed scenario SXXXXXX (STATUS)"
        P->>M: manifest.append(scenario, val_result, out_path, metadata) (auto-flushes every 50)
    end
    P->>M: finally: manifest.flush()
```

1. **Implicit Resume Filter (`lines 91-97`):**
   Filters `pending_scenarios = [s for s in scenarios if not manifest.is_completed(s.scenario_id)]`. Note that `manifest.is_completed` returns `True` **only** for scenarios with `status == "ACCEPTED"` (`manifest.py:79-81, 146-147`).
2. **Process Pool with Worker Recycling (`lines 106-108`):**
   Opens `mp.Pool(processes=n_workers, initializer=_worker_init, maxtasksperchild=50)`. Recycling each worker after 50 simulations bounds long-run RSS growth from SciPy/CoolProp/PyArrow allocations.
3. **Dynamic Load Balancing (`lines 119-121`):**
   Iterates over `pool.imap_unordered(_worker_run, worker_args, chunksize=1)` so fast-failing or short scenarios never block behind stiff 90-hour ODE integrations.
4. **Sequential Ledger Commit & Crash Safety (`lines 127-142`):**
   Recomputes `out_path` in the parent thread, calls `manifest.append(...)` (which flushes to disk every 50 completions), and guarantees a final `manifest.flush()` inside `finally:` (`lines 141-142`) even on `KeyboardInterrupt` or worker pool error.

---

## 3. Edge Cases, Bugs & Gotchas

1. **Resume is always active, and `REJECTED` scenarios are re-executed (`parallel.py:91-93`, `manifest.py:80`):**
   - Even without passing `--resume` on the CLI, re-running `generate` against an existing `--output` directory (without `--overwrite`) skips all previously `ACCEPTED` scenario IDs.
   - Because `is_completed` only tracks `ACCEPTED` IDs, every previously `REJECTED` scenario is **re-simulated** on resume (deterministically producing the exact same rejection if config & seed are unchanged!) and **appends a duplicate `REJECTED` row** to `manifest.parquet`!
2. **Phantom `output_path` for solver-crashed scenarios (`parallel.py:71-72` vs `132-140`):**
   When `sim_result.status == "FAILED"`, `_worker_run` rightly skips `save_trajectory`, so `rejected/trajectories/SXXXXXX.parquet` is never created. However, `run_parallel` (`lines 132-140`) still passes that path string to `manifest.append(...)`, causing `python -m data_generation validate` (`cli.py:370-377`) to report it as a missing Parquet file.
3. **Linux `fork` vs Numba / OpenMP state:**
   On Linux, `mp.Pool` uses the default `fork` start method after `_sample_scenarios` has already imported `engine`, loaded `temperature_shape_model.pkl`, and JIT-compiled Numba steady-state kernels in the parent process. Workers inherit warm Numba caches, which speeds startup, though as noted above OpenBLAS/OpenMP env vars should be set before launch if `n_workers > 1`.
4. **`n_workers <= 0` validation:** `argparse` accepts any `int` for `--workers`; passing `--workers 0` raises `ValueError: Number of processes must be at least 1` inside `mp.Pool`.

---

## 4. Cross-Links

- Single-scenario execution: [runner.md](runner.md)
- Acceptance / rejection checks: [validation.md](validation.md)
- Ledger persistence & `is_completed`: [manifest.md](manifest.md)
- Parquet trajectory writer: [serialization.md](serialization.md)

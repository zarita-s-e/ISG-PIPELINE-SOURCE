---
id: REF-BENCHMARKS-INDEX
title: "benchmarks/ — Solver Numerical Cost, CPU/GPU Vectorization & Colab Suite"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/benchmark
  - pipetwin/architecture
aliases:
  - "Benchmarks Package Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "benchmarks/__init__.py"
  - "benchmarks/run_benchmarks.py"
  - "tests/test_benchmarks.py"
---

# `benchmarks/` — Solver Numerical Cost, CPU/GPU Vectorization & Colab Suite

**Package root:** [`benchmarks/`](../../benchmarks/) | **Colab Notebook:** `colab_solver_benchmark.ipynb` | **Test Suite:** [`tests/test_benchmarks.py`](../../tests/test_benchmarks.py)

`benchmarks/` provides an end-to-end profiling, numerical-accuracy verification, and hardware-acceleration suite for the **Inlet–Outlet 1-D transient compressible gas pipeline digital twin**. Without modifying `engine/*` or mutating `configs/simulation_config.json`, it instruments the production `engine/` solver stage-by-stage, implements zero-allocation LLVM-compiled CPU solvers (`@njit(nogil=True)` + `numba.prange`), and provides batched `(B, N)` tensor PDE solvers across **NumPy**, **PyTorch** (`cpu`, `cuda`, `torch.compile`), and **JAX** (`jax.vmap` + XLA-fused `jax.lax.scan`) in both IEEE-754 `float64` and **Gauge-Pressure Conditioned `float32`** (`P - 6.5 MPa`).

---

## 1. Documentation Map

| Document | Scope |
|---|---|
| [`solver_cost_and_margins.md`](solver_cost_and_margins.md) | Theoretical $O(N \cdot N_{\text{stages}} \cdot N_{\text{steps}})$ complexity, acoustic CFL stiffness, 8-stage baseline cost anatomy, optimization margin root causes, full CPU/GPU solver methodology reference (`file:line`), measured 8-core benchmark tables, and `float64` vs raw/gauge-conditioned `float32` error analysis. |
| [`colab_setup.md`](colab_setup.md) | Step-by-step guide to running `colab_solver_benchmark.ipynb` and `--mode colab` on Google Colab GPUs (T4, L4, A100), preserving pre-installed CUDA `torch`/`jax`, batch scaling regimes ($B = 1 \dots 2048$), and exporting `colab_benchmark_results.zip`. |
| [`../latex/main.pdf`](../latex/main.pdf) (Ch. 16) | Formal mathematical formulation in [`ch16_solver_benchmarks.tex`](../latex/chapters/ch16_solver_benchmarks.tex) & equation cross-reference ledger in [`appB_code_map.tex`](../latex/appendices/appB_code_map.tex). |
| [`../testing/README.md`](../testing/README.md) | Automated unit, numerical-parity, CLI smoke, and notebook AST verification in [`tests/test_benchmarks.py`](../../tests/test_benchmarks.py). |

---

## 2. Subsystem Architecture & Data Flow

```mermaid
flowchart TD
  subgraph Assets["Read-Only Shipped Inlet–Outlet Assets"]
    CFG["configs/simulation_config.json"]
    SURV["data/elevation_profile.csv & temperature_shape_model.pkl"]
    PVT["lookup_tables/gas_properties_mixture_*.npz"]
  end

  subgraph Common["benchmarks/common.py (Problem & Reference Layer)"]
    BC["BenchmarkCase & build_benchmark_case()"]
    BB["build_benchmark_batch(B, N) -> (B, N) dicts"]
    REF["compute_reference_solution (DOP853 rtol=1e-9)"]
  end

  subgraph CPU["CPU Profiling & Solvers"]
    PROF["cpu_profiling.py: profile_baseline_engine()"]
    SCIPY["cpu_solvers.py: solve_scipy (RK45/RK23/DOP853/BDF/Radau + fastRHS)"]
    NUMBA["cpu_solvers.py: solve_numba_rk4 / rk45 & prange(B) batch"]
  end

  subgraph GPU["benchmarks/gpu_solvers.py — Batched (B, N) Tensor Solvers"]
    NPB["NumpyBatchedSolver (SIMD float64 / gauge-float32)"]
    TORCH["TorchBatchedSolver (CUDA eager & torch.compile)"]
    JAX["JaxBatchedSolver (jax.vmap + XLA lax.scan)"]
  end

  subgraph Harness["Execution Harnesses & Outputs"]
    CLI["benchmarks/run_benchmarks.py (--mode quick|full|colab)"]
    NB["colab_solver_benchmark.ipynb (9-cell Colab GPU notebook)"]
    OUT["benchmark_summary.json, exp1..5 CSVs, benchmark_report.md, 4 PNGs"]
  end

  CFG & SURV & PVT --> BC & BB
  BC --> PROF & SCIPY & NUMBA & REF
  BC & BB --> NPB & TORCH & JAX
  PROF & SCIPY & NUMBA & NPB & TORCH & JAX & REF --> CLI & NB
  CLI & NB --> OUT
```

---

## 3. Source Module Inventory

| Path | Lines | Responsibility |
|---|---:|---|
| [`benchmarks/__init__.py`](../../benchmarks/__init__.py) | 60 | Public package exports for benchmark builders, baseline profiler, and CPU solver entrypoints. |
| [`benchmarks/common.py`](../../benchmarks/common.py) | 1,088 | `BenchmarkCase` dataclass, cached asset loader, 4 transient presets (`steady_hold`, `scheduled_ramp`, `abrupt_demand`, `supply_drop`), `@njit` batched steady-state initializer `build_benchmark_batch`, `compute_cfl_safe_dt`, tight `DOP853` reference solver, and `compute_accuracy_metrics`. |
| [`benchmarks/cpu_profiling.py`](../../benchmarks/cpu_profiling.py) | 458 | `profile_baseline_engine`: clean un-instrumented `engine/` timing plus exclusive 8-stage call-count and wall-clock decomposition. |
| [`benchmarks/cpu_solvers.py`](../../benchmarks/cpu_solvers.py) | 2,020 | `solve_scipy` (`RK45`, `RK23`, `DOP853`, sparse-Jacobian `BDF`/`Radau`, `use_fast_rhs`), `fused_pvt_lookup_1d`, zero-allocation `@njit(nogil=True)` `solve_numba_rk4` & `solve_numba_rk45` (FSAL + dense output), and multi-core `numba.prange(B)` batch drivers. |
| [`benchmarks/gpu_solvers.py`](../../benchmarks/gpu_solvers.py) | 2,749 | Hardware/backend discovery (`get_compute_environment`), polymorphic `(B, N)` kernels, `NumpyBatchedSolver`, `TorchBatchedSolver` (`cuda` + `torch.compile`), `JaxBatchedSolver` (`vmap` + `lax.scan`), `float32` gauge conditioning (`P - 6.5 MPa`), and unified `solve_batched`. |
| [`benchmarks/run_benchmarks.py`](../../benchmarks/run_benchmarks.py) | 1,966 | Reproducible 5-experiment CLI runner (`quick`, `full`, `colab`), CSV/JSON/Markdown emitters, and 4 Matplotlib PNG plot generators (`--plot`). |
| [`benchmarks/run_sim_config_perf.py`](../../benchmarks/run_sim_config_perf.py) | 595 | Dedicated 371-hour (`15.46-day`, `N = 40`) `configs/simulation_config.json` field-replay performance & GPU ensemble batch runner (`B = 1 .. 4096`). |
| [`benchmarks/scada_accuracy.py`](../../benchmarks/scada_accuracy.py) | 1,180 | 5-study SCADA ground-truth accuracy benchmark against `data/scada_transient_317h.csv` (ablation `M0..M6`, solver-fidelity parity, full-PDE 2D/3D calibration via `JAX GPU` / `Numba prange`, regime & mesh analysis, Monte Carlo UQ). |
| [`benchmarks/scada_plots.py`](../../benchmarks/scada_plots.py) | 565 | Article-grade 300-DPI PNG + vector PDF plotting suite (8 figures, Okabe–Ito palette, journal styling clearing `engine/plotting.py`'s dark theme). |
| `colab_solver_benchmark.ipynb` | 611 | Turnkey Google Colab GPU notebook (hardware check, non-destructive setup, Pascal-level parity gate, interactive Exps 1–5 up to `B = 2048`, `colab_benchmark_results.zip` download). |
| `colab_sim_config_perf.ipynb` | 124 | Self-contained Google Colab GPU notebook embedding `simulation_config.json`, Inlet/Outlet field CSVs, PCHIP thermal model, and `.npz` table for zero-setup cloud execution. |
| `colab_scada_accuracy_benchmark.ipynb` | 220 | Self-contained article-grade Google Colab / Jupyter notebook benchmarking simulator accuracy against 371-hour `data/scada_transient_317h.csv` SCADA ground truth with 8 publication-ready PNG/PDF figures and ZIP download. |
| [`tests/test_benchmarks.py`](../../tests/test_benchmarks.py) | 490 | Fast (`< 15 s`) pytest suite covering parity, batch solvers, `float32` gauge conditioning, `--mode quick --plot`, notebook AST/import checks, and `simulation_config.json` SHA-256 immutability. |

---

## 4. Quick-Start CLI Commands

Run all local commands from the repository root (`PipeTwin-450/`) using `./venv/bin/python`:

```bash
# 1. Fast smoke benchmark (< 5 s) — runs all 5 experiments at reduced scale + renders 4 PNGs
MPLBACKEND=Agg ./venv/bin/python -m benchmarks.run_benchmarks \
    --mode quick \
    --output-dir /tmp/pipetwin_quick_bench \
    --plot

# 2. Full local CPU benchmark suite (N=25..400, 4 presets x 12h, B=1..256, FP64 vs FP32 gauge)
MPLBACKEND=Agg ./venv/bin/python -m benchmarks.run_benchmarks \
    --mode full \
    --output-dir /tmp/pipetwin_solver_benchmarks \
    --plot

# 3. Google Colab GPU benchmark mode (sweeps B=1..2048 across CUDA PyTorch & JAX XLA)
MPLBACKEND=Agg python -m benchmarks.run_benchmarks \
    --mode colab \
    --output-dir /tmp/inlet_colab_benchmarks \
    --plot

# 4. Run automated benchmark & Colab-notebook verification tests
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/test_benchmarks.py -v
```

> [!IMPORTANT]
> **Workspace hygiene:** Never write benchmark outputs directly into the repository root unless targeting the gitignored `benchmark_results/` folder. Prefer `/tmp/pipetwin_solver_benchmarks` locally and `/tmp/inlet_colab_benchmarks` on Google Colab so `validate_repo.py` workspace cleanliness checks pass cleanly.

---

## 5. Headline Speedup & Precision Summary (8-Core Local CPU)

Measured via `--mode full` (`/tmp/pipetwin_solver_benchmarks/benchmark_summary.json`):

- **Baseline `engine/` Bottlenecks (`N = 50, 12 h`):** Clean median runtime is **`3,748.02 ms`** (`3.20 sim-h/s`), of which **`81.1%`** is recoverable Python/SciPy dispatch, scalar post-processing (`compute_line_pack`), `interp1d` closures, duplicate PVT lookups, and per-stage heap allocations.
- **Single-Scenario Fused Numba `@njit` (`N = 50, 12 h`, 4 presets):** `solve_numba_rk45` averages **`95.40 ms`** warm (**`126.67 sim-h/s`**, **`35.54x`** speedup over baseline ODE; up to **`81.46x`** at `N = 25`) with worst-case error **`0.819 Pa`** vs `DOP853 (rtol=1e-9)`.
- **Fine-Grid Stiffness (`N = 400`, $\Delta x = 1.13\text{ km}$):** A-stable implicit `SciPy_Radau_fastRHS` with sparse Jacobian (`nnz = 6N - 5`) takes `1,764` RHS evaluations vs `35,816` for explicit `RK45` (**`12.16x`** speedup), while CFL-clamped `solve_numba_rk4` reaches **`16.43x`** (`724.44 ms`, `2.76 Pa` max error).
- **Multi-Core Batch Throughput (`B = 64, N = 50, 4 h`):** `solve_numba_batch_rk45_prange` reaches **`69.13 scenarios/s`** (**`276.50 pipeline-h/s`**, **`120.76x`** over sequential baseline).
- **Gauge-Conditioned `float32` (`P - 6.50 MPa`):** Reduces 12 h `RK4` FP32 rounding error by **`19.1x–33.5x`** (`43.45 Pa → 1.42 Pa` on `abrupt_demand`) and linepack drift from `54.40 kg` to `1.09 kg` while running **`2.05x` faster** than `float64` at `B = 256` on CPU SIMD (and unlocking `32x–64x` higher FP32 vs FP64 throughput on Colab T4/L4 GPUs).

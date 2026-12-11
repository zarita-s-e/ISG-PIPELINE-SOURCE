---
id: GUIDE-BENCHMARKS-COLAB-SETUP
title: "Google Colab GPU Execution Guide (colab_solver_benchmark.ipynb)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/benchmark
  - pipetwin/architecture
aliases:
  - "Colab Solver Benchmark Setup"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "benchmarks/run_benchmarks.py"
  - "benchmarks/gpu_solvers.py"
---

# Google Colab GPU Execution Guide (`colab_solver_benchmark.ipynb`)

Complete setup, dependency, and execution reference for running the Inlet–Outlet batched GPU solver benchmarks (`colab_solver_benchmark.ipynb` and [`benchmarks/run_benchmarks.py`](../../benchmarks/run_benchmarks.py) `--mode colab`) on Google Colab NVIDIA GPUs (**T4**, **L4**, **A100**).

---

## 1. Selecting a Colab GPU Runtime & Hardware Characteristics

1. Open Google Colab and upload `colab_solver_benchmark.ipynb` (or open it directly from your cloned GitHub / Google Drive workspace).
2. In the top menu, select **Runtime → Change runtime type → Hardware accelerator → GPU** (`T4 GPU`, `L4 GPU`, or `A100 GPU`).

| Colab GPU Tier | Architecture / SM | VRAM | Mem. Bandwidth | Peak FP64 : FP32 Ratio | Recommended Solver Precision Mode |
|---|---|---:|---:|---|---|
| **Tesla T4** (Free / Pro) | Turing (`SM 7.5`) | 16 GB GDDR6 | ~320 GB/s | `1 : 32` (~0.25 vs 8.1 TFLOPS) | **`dtype="float32", use_gauge_state=True`** for max throughput; `float64` for exact reference parity |
| **NVIDIA L4** (Colab Pro) | Ada Lovelace (`SM 8.9`) | 24 GB GDDR6 | ~300 GB/s | `1 : 64` (~0.47 vs 30.3 TFLOPS) | **`dtype="float32", use_gauge_state=True`** (`< 1.5 Pa` error over 12 h, full FP32 rate) |
| **NVIDIA A100** (Colab Pro+) | Ampere (`SM 8.0`) | 40 / 80 GB HBM2e | 1,555–2,039 GB/s | `1 : 2` (9.7 vs 19.5 TFLOPS) | Either **`float64`** (hardware FP64 Tensor/SIMD units) or **`float32` + gauge** |

> [!TIP]
> Because **T4** and **L4** throttle IEEE-754 `float64` arithmetic by `32x–64x` relative to `float32`, enabling **Gauge-Pressure State Conditioning** (`dtype="float32", use_gauge_state=True, p_ref=6.5e6` in [`benchmarks/gpu_solvers.py`](../../benchmarks/gpu_solvers.py)) unlocks native FP32 throughput while keeping 12-hour transient pressure accuracy within **`0.21–1.42 Pa`** (`< 0.015 mbar`; see [`solver_cost_and_margins.md`](solver_cost_and_margins.md#6-ieee-754-float64-vs-raw-float32-vs-gauge-conditioned-float32)).

---

## 2. Preserving Colab's Pre-Installed CUDA `torch` & `jax`

> [!WARNING]
> **Do NOT run `pip install -r requirements.txt` or `pip install torch jax` unconditionally on Google Colab!**
> Google Colab images ship with CUDA-matched builds of **PyTorch** (`torch` + TorchInductor `torch.compile`) and **JAX** (`jax` + CUDA/PJRT `jaxlib`) pre-compiled against the container's exact CUDA/cuDNN driver stack. Installing `requirements.txt` (which targets CPU-only local environments and omits CUDA wheels) or reinstalling `torch`/`jax` risks downgrading to CPU-only wheels or triggering XLA/CUDA version mismatches.

**Correct minimal Colab dependency installation** (implemented automatically via `importlib.util.find_spec` in **Cell 2** of `colab_solver_benchmark.ipynb`):

```bash
# Install ONLY missing physics/JIT helpers — leaves pre-installed CUDA torch & jax untouched
python -m pip install -q CoolProp numba scipy pandas pyyaml joblib matplotlib
```

Key runtime flags handled automatically by [`benchmarks/gpu_solvers.py`](../../benchmarks/gpu_solvers.py):
- **JAX 64-bit precision (`jax_enable_x64`):** JAX defaults to truncating `float64` arrays to `float32` unless explicitly enabled. Both Cell 1 of `colab_solver_benchmark.ipynb` and [`JaxBatchedSolver.__init__`](../../benchmarks/gpu_solvers.py#L1910-L1911) call `jax.config.update("jax_enable_x64", True)` whenever `dtype == "float64"`.
- **Accurate asynchronous GPU timing:** CUDA kernel launches and JAX XLA dispatches are asynchronous. [`TorchBatchedSolver.solve`](../../benchmarks/gpu_solvers.py#L1814-L1842) uses `torch.cuda.synchronize()` and hardware `torch.cuda.Event(enable_timing=True)` timers, while [`JaxBatchedSolver.solve`](../../benchmarks/gpu_solvers.py#L2255-L2269) separates `.lower(...).compile()` XLA compilation (`compile_warmup_s`) from `.block_until_ready()` execution (`solve_wall_s`).

---

## 3. Step-by-Step Walkthrough of `colab_solver_benchmark.ipynb`

### Providing the Repository to Colab (Three Supported Options in Cell 2)

Before running Cell 2, provide the repository via any of the three mechanisms auto-detected by `locate_or_unpack_repo()`:
1. **Upload a repository zip (`inlet_outlet_pipeline.zip`)** to `/content/inlet_outlet_pipeline.zip`:
   ```bash
   # Create a lightweight zip locally from the repo root (excluding venv/ and data/*_run*/):
   git archive --format=zip --output=/tmp/inlet_outlet_pipeline.zip HEAD
   ```
2. **Google Drive mount:** Place `inlet_outlet_pipeline.zip` in `MyDrive/` and set `MOUNT_GOOGLE_DRIVE = True` in Cell 2.
3. **Git clone:** Set `REPO_GIT_URL = "https://github.com/<org>/<repo>.git"` (or `os.environ["PIPETWIN_REPO_URL"]`) in Cell 2.

### Notebook Cell Map

| Cell | Title | What It Executes & Verifies |
|---|---|---|
| **Intro** | Markdown Overview | Summarizes the 5 experiments, hardware inspection, parity gate, and export archive. |
| **Cell 1** | Hardware & Accelerator Check | Queries `nvidia-smi` (GPU model, driver, VRAM, SM capability), logical CPUs, system RAM, PyTorch CUDA + `torch.compile` + TF32 status, and JAX XLA GPU devices (`jax_enable_x64=True`). |
| **Cell 2** | Zero-Conflict Repo Setup | Locates/unpacks the repo, `chdir`s to `REPO_ROOT`, installs only missing packages (`CoolProp`, `numba`, etc.) without touching `torch`/`jax`, and prints `list_available_gpu_backends()` (`numpy_batched`, `torch_cuda`, `torch_cuda_compiled`, `jax_gpu`). |
| **Cell 3** | **Strict Numerical Parity Gate** | Solves `abrupt_demand` (`N=50, 4h`) across `Baseline_SciPy_RK45`, `Numba_RK45_fused`, `Numba_RK4_fused`, `NumpyBatchedSolver`, `torch_cuda`, `torch_cuda_compiled`, and `jax_gpu` (`float64` + `float32` gauge), asserting `max_pressure_err_Pa <= 10–15 Pa` vs `DOP853 (rtol=1e-9)` before any benchmark timing starts. |
| **Cell 4** | Exp 1: Baseline Cost Anatomy | Runs `run_exp1_cost_anatomy(COLAB_CFG)` (`N=50, 12h`), saves `exp1_cost_anatomy.csv`, and plots the 8-stage breakdown bar chart. |
| **Cell 5** | Exp 2: Grid Stiffness Scaling | Sweeps $N \in \{25, 50, 100, 200, 400\}$ across SciPy explicit/implicit, Fused Numba, and GPU backends (`exp2_grid_scaling.csv`) + log-log scaling plots. |
| **Cell 6** | Exp 3: Method Pareto Frontier | Evaluates all CPU & GPU solvers across all 4 presets (`N=50, 12h`), separating cold JIT/XLA compile latency from warm throughput (`exp3_method_comparison.csv`). |
| **Cell 7** | Exp 4: GPU Batch Scaling | Sweeps **$B \in \{1, 4, 16, 64, 256, 1024, 2048\}$** concurrent 4-hour scenarios (`exp4_batch_scaling.csv`), plotting `scenarios/sec` and `pipeline-hours/sec`. |
| **Cell 8** | Exp 5: Precision Conditioning | Quantifies `float64` vs `float32_raw` vs `float32_gauge` (`P - 6.5 MPa`) ULP spacing, 12 h error, and `B=256` GPU throughput (`exp5_precision_conditioning.csv`). |
| **Cell 9** | Archive & Download | Renders the 4 publication PNGs (`180 DPI`), writes `benchmark_report.md` & `benchmark_summary.json`, packs `/tmp/colab_benchmark_results.zip`, optionally copies to Google Drive, and triggers `google.colab.files.download`. |

---

## 4. Running via Headless CLI on Colab (or Any Cloud GPU VM)

Instead of stepping through cells interactively, you can execute the entire 5-experiment Colab suite in a single command from a Colab terminal or `!` shell cell:

```bash
MPLBACKEND=Agg python -m benchmarks.run_benchmarks \
    --mode colab \
    --output-dir /tmp/inlet_colab_benchmarks \
    --plot
```

| CLI Flag | Values / Default | Behavior |
|---|---|---|
| `--mode` | `quick` \| `full` \| `colab` | `colab` enables full 12 h single-scenario runs, $N \in \{25 \dots 400\}$, **$B \in \{1 \dots 2048\}$** batch scaling, and $B = 256$ precision throughput benchmarks across all detected CUDA/XLA backends. |
| `--output-dir` | `/tmp/pipetwin_solver_benchmarks` | Target directory for `benchmark_summary.json`, `benchmark_report.md`, `exp1..5_*.csv`, and PNG plots. |
| `--plot` | `False` (flag) | Generates `cost_breakdown.png`, `grid_scaling.png`, `method_accuracy_speed.png`, and `batch_throughput_scaling.png` at `180 DPI`. |
| `--quiet` | `False` (flag) | Suppresses per-experiment progress messages. |

---

## 5. Understanding GPU Batch Scaling Regimes ($B = 1$ vs $B \ge 256$)

When inspecting Experiment 4 (`batch_throughput_scaling.png`), GPU performance transitions across three distinct hardware regimes as batch size $B$ grows:

1. **Latency-Bound Regime ($B = 1 \dots 16$):**
   - For $N = 50$, a single scenario state tensor $(1, 50)$ occupies just `400 bytes` (`float64`) — orders of magnitude too small to saturate a GPU's thousands of streaming multiprocessor (SM) lanes.
   - **Eager PyTorch (`torch_cuda`)** pays Python-to-CUDA kernel-launch overhead (~`5–15 μs` per op × dozens of ops × `2,880` RK4 steps), so wall time is nearly flat from $B = 1$ to $B = 16$.
   - **`torch.compile` (`torch_cuda_compiled`)** fuses elementwise ops inside `_rk4_step_eager` / `_rk45_step_eager` ([`gpu_solvers.py:1419-1423`](../../benchmarks/gpu_solvers.py#L1419-L1423)) into fewer Triton kernels, cutting launch overhead substantially.
   - **JAX XLA (`jax_gpu`)** compiles the *entire* multi-thousand-step trajectory (`jax.lax.scan` + `jax.lax.fori_loop` / `jax.lax.while_loop`; [`gpu_solvers.py:2191-2542`](../../benchmarks/gpu_solvers.py#L2191-L2542)) into a single XLA program with **zero Python host-device roundtrips** during integration.
   - Nevertheless, for strictly single-scenario ($B = 1$) interactive runs, CPU `Numba_RK45_fused` (`~25–41 ms` for 4 h, `95 ms` for 12 h) remains hard to beat in raw latency because the entire `8 KB` state resides in L1 CPU cache.
2. **Transition / SM Occupancy Regime ($B = 64 \dots 256$):**
   - Tensor dimensions `(B, N) = (256, 50)` (`12,800` nodes/segments per stage) fill GPU warps across all SMs, amortizing launch/scan overhead and yielding near-linear gains in `scenarios/sec` and `pipeline-hours/sec`.
3. **HBM Bandwidth & Compute-Bound Regime ($B = 1024 \dots 2048$):**
   - Warps are fully saturated (`51,200–102,400` spatial points per stage), and throughput approaches the GPU's HBM/GDDR6 bandwidth and FP32/FP64 arithmetic roof. Here `float32 + use_gauge_state=True` delivers its largest multiplier over `float64` (especially on T4/L4 GPUs where FP64 units are `1:32` / `1:64` limited) while keeping trajectory memory (`(2048, 241, 50)` = `~99 MB` in `float32`) comfortably inside 16 GB VRAM.

---

## 6. Bringing Colab Results Back to the Repository

After Cell 9 downloads `colab_benchmark_results.zip`, unpack it into the gitignored `benchmark_results/colab/` directory locally for inspection or comparison:

```bash
mkdir -p benchmark_results/colab
unzip -o ~/Downloads/colab_benchmark_results.zip -d benchmark_results/colab
ls -la benchmark_results/colab
```

Both `benchmark_results/` and `colab_benchmark_results.zip` are listed in [`.gitignore`](../../.gitignore), ensuring [`validate_repo.py`](../../validate_repo.py) and `git status` remain clean.

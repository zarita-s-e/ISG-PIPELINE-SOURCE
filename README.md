# KBA–HRM Gas Pipeline Digital Twin

A physics-based 1-D transient gas-pipeline simulator, synthetic scenario generator, ML windowing pipeline, and PyQt6 desktop digital twin for the **KBA → HRM** 48-inch, 450.085 km natural-gas transmission pipeline (In Salah Gas).

- **Verified Developer & Agent Reference:** [`docs/INDEX.md`](docs/INDEX.md)
- **Coding Agent Orientation & Gotchas:** [`AGENTS.md`](AGENTS.md)
- **Mathematical & Physical Formulation (LaTeX):** [`docs/latex/`](docs/latex/)
- **Historical Legacy Docs:** Superseded unverified pre-v4 docs remain preserved in git history (`7eda617`).

---

## Architecture Overview

| Subsystem | Path | Description | Docs |
|---|---|---|---|
| **Physics Engine** | [`engine/`](engine/) | 1-D non-isothermal / isothermal compressible gas flow solver (`scipy.integrate.solve_ivp` `RK45`), Numba `@njit` spatial derivatives, Haaland friction, 2-D bilinear CoolProp PVT table lookups (`lookup_tables/*.npz`), PCHIP axial temperature profile, Brent steady-state matching, and OLS linepack capacitance ($k_c$) + drift calibration. | [`docs/engine/README.md`](docs/engine/README.md) |
| **Synthetic Data Generation (Phase 1)** | [`data_generation/`](data_generation/) (`cli.py`, `config.py`, `configs/`, `simulation/`) | Latin-hypercube / envelope operating-point sampling, pre-event history generation, transient disturbance families (`inlet_shutdown`, `fsm_continuous`, `maintenance_intervention`, etc.), parallel simulation execution, physics/stability QA gates, and Parquet trajectory archiving. | [`docs/data_generation/README.md`](docs/data_generation/README.md) |
| **ML Windowing & Analysis (Phase 2)** | [`data_generation/ml_prep/`](data_generation/ml_prep/), [`data_generation/analysis/`](data_generation/analysis/) | Stratified `train`/`validation`/`test` splitting, sliding lookback/horizon window extraction, channel normalization statistics, derived operational labels, coverage metrics, QA reports, and Streamlit dashboards. | [`docs/ml_and_analysis/README.md`](docs/ml_and_analysis/README.md) |
| **Desktop GUI & Test Suite** | [`GUI.py`](GUI.py), [`GUI/`](GUI/), [`tests/`](tests/) | 8-tab PyQt6 desktop interface with background `QThread` workers for PVT generation, transient simulation, steady-state roughness matching, and transient $k_c$/drift calibration, plus unit/integration `pytest` suites. | [`docs/gui_and_tests/README.md`](docs/gui_and_tests/README.md) |
| **Solver Benchmarks & GPU Vectorization** | [`benchmarks/`](benchmarks/), [`colab_solver_benchmark.ipynb`](colab_solver_benchmark.ipynb), [`tests/test_benchmarks.py`](tests/test_benchmarks.py) | 8-stage `engine/` cost profiler, sparse-Jacobian implicit `BDF`/`Radau`, zero-allocation fused `@njit` `RK4`/`RK45` + `prange(B)` CPU solvers (`35.5x` single, `120.8x` batch), batched `(B, N)` NumPy / PyTorch CUDA (`torch.compile`) / JAX XLA (`vmap + lax.scan`) solvers, gauge-conditioned `float32` (`P - 6.5 MPa`), and turnkey Google Colab GPU notebook. | [`docs/benchmarks/README.md`](docs/benchmarks/README.md) |
| **Configs, Field Data & Runners** | [`configs/`](configs/), [`data/`](data/), [`lookup_tables/`](lookup_tables/), [`validate_repo.py`](validate_repo.py), [`pytest.ini`](pytest.ini), `*.sh` | Shared `simulation_config.json`, block-valve elevation survey (`BV_x_z.csv`), DCS telemetry (`TRANSIENT.csv`), PCHIP temperature shape pickle, non-intrusive repo validation suite, shell runners, and Google Drive exporter. | [`docs/repository/README.md`](docs/repository/README.md) |

---

## Installation

Create a virtual environment (Python 3.10–3.13; the repo's checked-in `venv/` uses **Python 3.12.3**) and install pinned dependencies from [`requirements.txt`](requirements.txt):

```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
```

> **Note on `./venv/bin/pip`:** The existing `venv/bin/pip` wrapper in this workspace has a stale shebang pointing to a previous folder name; always invoke `pip` via `./venv/bin/python -m pip ...`.

### Optional Dependencies (Not in `requirements.txt`)

Web dashboards, DuckDB reporting, Excel export, and Google Drive upload use optional packages omitted from `requirements.txt`:

```bash
# For `data_generation/scenario_configurator.py` and `data_generation/analysis/{dashboard,generate_report}.py`:
./venv/bin/python -m pip install streamlit duckdb

# Optional: `.xlsx` spreadsheet export in `GUI/tabs/export.py` and Google Drive API in `export_to_gdrive.py`:
./venv/bin/python -m pip install openpyxl pydrive2
```

> **Note:** Always read generated `.parquet` files using the `venv` Python (`pyarrow==25.0.1`); older system `pyarrow` builds fail with `OSError: Repetition level histogram size mismatch`. See [`docs/repository/requirements.md`](docs/repository/requirements.md).

---

## Quickstart & Entry Points

> **Working Directory:** Run all commands from the repository root (`KBA-HRM PIPELINE (STABLE 3-9-26)/`). Relative paths in `engine/properties.py`, `data_generation/config.py`, and `GUI/main_window.py` resolve against the repo root.

### 1. Desktop GUI (`GUI.py`)

```bash
./venv/bin/python GUI.py
```

Launches `GUI.main.main()`. Import or export simulator configurations via `configs/simulation_config.json` (see [`docs/repository/configs.md`](docs/repository/configs.md)).

### 2. Synthetic Data & ML Pipeline CLI (`python -m data_generation`)

```bash
# Phase 1 — Generate synthetic physics trajectories
./venv/bin/python -m data_generation generate \
    --config data_generation/configs/simulation.yaml \
    --output dataset_output \
    --n-scenarios 100 \
    --seed 42 \
    --workers 4 \
    --overwrite

# Phase 2 — Extract ML lookback/forecast windows & normalization stats
./venv/bin/python -m data_generation prepare-ml \
    --dataset dataset_output \
    --config data_generation/configs/ml_prep.yaml \
    --output dataset_output_ml \
    --seed 42

# Dataset QA & coverage inspection
./venv/bin/python -m data_generation validate --dataset dataset_output
./venv/bin/python -m data_generation coverage --dataset dataset_output
```

Additional `generate` flags: `--dry-run`, `--resume`, `--max-failures N`, `--save-full-state`, `--scenario-family <name>`, `--scenario-file <yaml>`. Full CLI reference: [`docs/data_generation/cli.md`](docs/data_generation/cli.md).

### 3. Shell Runners, Stats & Cloud Execution

| Script | Command | Behavior & Notes |
|---|---|---|
| [`run_pipeline.sh`](run_pipeline.sh) | `./run_pipeline.sh [N_SCENARIOS=1000] [WORKERS=8]` | **Recommended local runner.** Runs Phase 1 (`simulation.yaml` → `dataset_output/`) then Phase 2 (`ml_prep.yaml` → `dataset_output_ml/`). |
| [`run_kaggle.sh`](run_kaggle.sh) | `./run_kaggle.sh [N=5000] [WORKERS=16] [GDRIVE_PATH]` | Installs headless packages via `pip`, then runs Phase 1 + Phase 2 (`export_to_gdrive.py` in Step 4 is commented out by default). |
| [`run_generation_full.sh`](run_generation_full.sh) | `./run_generation_full.sh` | Illustrative template showing all Phase 1 `generate` CLI flags against `data_generation/configs/simulation.yaml`. |
| [`extract_stats.py`](extract_stats.py) | `./venv/bin/python extract_stats.py [--ml-dir dataset_output_ml]` | Summarizes scenario families, unique `window_id` counts, row counts, and Parquet schema for a Phase 2 ML dataset (`compute_ml_stats`). |
| [`export_to_gdrive.py`](export_to_gdrive.py) | `./venv/bin/python export_to_gdrive.py --sim-dir dataset_output --ml-dir dataset_output_ml` | Compresses datasets into `kaggle_zips/*.zip` and exports via mounted Drive, PyDrive2, or `rclone`. |

See [`docs/repository/top_level_scripts.md`](docs/repository/top_level_scripts.md) for full details on scripts and notebooks ([`kaggle_notebook.ipynb`](kaggle_notebook.ipynb), [`colab_solver_benchmark.ipynb`](colab_solver_benchmark.ipynb), [`notebooks/`](notebooks/)).

### 4. Solver Profiling, CPU/GPU Benchmarks & Google Colab

```bash
# Quick local benchmark smoke check (< 5 s) or full 5-experiment CPU suite
MPLBACKEND=Agg ./venv/bin/python -m benchmarks.run_benchmarks --mode quick --output-dir /tmp/kba_quick_bench --plot
MPLBACKEND=Agg ./venv/bin/python -m benchmarks.run_benchmarks --mode full --output-dir /tmp/kba_solver_benchmarks --plot
```

For CUDA PyTorch (`torch.compile`) and JAX XLA (`vmap + lax.scan`) batch benchmarks up to `B = 2048` on Google Colab GPUs (T4/L4/A100), open [`colab_solver_benchmark.ipynb`](colab_solver_benchmark.ipynb) and follow [`docs/benchmarks/colab_setup.md`](docs/benchmarks/colab_setup.md).

### 5. Running Tests & Repository Validation

```bash
# Full unit & integration test suite (configured via pytest.ini; headless-safe for PyQt6 & Matplotlib)
MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen ./venv/bin/python -m pytest -v

# Full non-intrusive repository validation (data/PVT/PCHIP checks, JSON/YAML/ipynb/sh syntax,
# Markdown links, pytest suite, isolated TemporaryDirectory Phase 1 -> Phase 2 -> QA smoke test,
# and configs/simulation_config.json SHA-256 immutability verification)
./venv/bin/python validate_repo.py
```

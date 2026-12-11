---
id: REF-REPO-REQUIREMENTS
title: "Dependencies & Python Environment (requirements.txt & pyproject.toml)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Python Environment & Requirements"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "requirements.txt"
  - "pyproject.toml"
---

# Dependencies & Python Environment (`requirements.txt` & `pyproject.toml`)

This document details every package declared in [`requirements.txt`](../../requirements.txt) and [`pyproject.toml`](../../pyproject.toml), maps each direct dependency to the repository modules that import it, lists optional extras, and documents critical binary/ABI compatibility constraints.

---

## 1. Python Interpreter & Virtual Environment

- **Target Python:** **Python $\ge 3.10$** (verified on **Python 3.12.3** in `./venv/bin/python`), provided binary wheels exist for `CoolProp`, `numba`/`llvmlite`, `pyarrow`, and `torch`.
- **Virtualenv `pip` invocation:** Always invoke pip via `./venv/bin/python -m pip ...` from the repository root.
- **Setup & verification:**
  ```bash
  python3 -m venv venv
  ./venv/bin/python -m pip install -r requirements.txt
  # Optional Visual EDA Studio (Streamlit + Plotly):
  ./venv/bin/python -m pip install -e ".[studio]"
  MPLBACKEND=Agg ./venv/bin/python -m pytest -q
  ./venv/bin/python validate_repo.py
  ```

---

## 2. Core Runtime Dependencies (`requirements.txt`)

`requirements.txt` declares the headless core runtime, physics engine, columnar PyArrow Parquet I/O, differentiable physics gates, visualization, and test dependencies:

| Package | Specifier | Role | Importing Modules |
|---|---|---|---|
| `CoolProp` | `>=8.0.0` | Offline GERG-2008 / HEOS thermodynamic & transport property tabulation (`PropsSI`, `AbstractState`) | `engine/{PVT_lookup,PVT_lookup_multicomponent,data_structures}.py` |
| `numba` | `>=0.60.0` | `@njit(cache=True)` JIT compilation of inner PDE, friction, bilinear lookup, and `prange` batch loops | `engine/{properties,friction,steady_state,transient_kernels}.py`, `benchmarks/{common,cpu_solvers}.py` |
| `numpy` | `>=1.26.4` | Core array & linear algebra types | Every numerical module across `engine/`, `data_generation/`, `eda_studio/`, `benchmarks/`, and `tests/` |
| `scipy` | `>=1.11.4` | `solve_ivp` (`RK45`/`BDF`/`Radau`/`DOP853`), `brentq`, `PchipInterpolator`, `RegularGridInterpolator`, `interp1d`, `minimize_scalar`, `qmc`, `fft.dst` | `engine/{simulation,steady_state,properties,boundary_conditions,geo_kc_calibration,pvt_helpers,PVT_lookup*}.py`, `data_generation/`, `benchmarks/` |
| `joblib` | `>=1.3.0` | Deserializing `data/temperature_shape_model.pkl` at `engine.properties` import time | `engine/properties.py:33` |
| `pandas` | `>=2.1.0` | CSV & Parquet tabular I/O, QA aggregation, manifest manipulation | `engine/{properties,plotting,geo_kc_calibration}.py`, `data_generation/`, `eda_studio/`, `benchmarks/` |
| `pyarrow` | `>=20.0.0` | Pure PyArrow Apache Parquet serialization (`pq.ParquetFile`, row-group lazy reads, `pd.read_parquet`/`to_parquet`) | `data_generation/{pool_io,prepare_ml,simulation/serialization}.py`, `eda_studio/io_layer.py`, `kaggle/lib/pipetwin_train/{data_loader,mhe_eval}.py` |
| `PyYAML` | `>=6.0.0` | Modular YAML config loading (`yaml.safe_load` / `safe_dump`) | `data_generation/{config,scenario_configurator,analysis/dashboard}.py`, `eda_studio/` |
| `torch` | `>=2.1.0` | Differentiable Gate D autograd/DataLoader checks, batched GPU PDE benchmarks, Kaggle DDP surrogate training & MHE | `data_generation/qa_audit.py`, `benchmarks/gpu_solvers.py`, `kaggle/lib/pipetwin_train/*.py`, `notebooks/colab_gpu_train_benchmark_v4_1.ipynb` |
| `matplotlib` | `>=3.8.0` | Static and headless (`MPLBACKEND=Agg`) engineering plots and publication benchmark figures | `engine/plotting.py`, `benchmarks/{run_benchmarks,scada_plots}.py`, `data_generation/analysis/generate_report.py`, `kaggle/lib/pipetwin_train/{engine,benchmark_viz}.py` |
| `pillow` | `>=10.0.0` | Image utilities and figure export | `data_generation/analysis/dashboard.py`, `tests/test_engine_plotting_and_utils.py` |
| `plotly` | `>=5.22.0` | Interactive HTML 3D PVT surfaces, calibration diagnostics, and Streamlit EDA charts | `engine/{PVT_lookup,PVT_lookup_multicomponent,geo_kc_calibration}.py`, `eda_studio/plots.py`, `data_generation/{scenario_configurator,analysis/dashboard}.py` |
| `seaborn` | `>=0.13.0` | Plot styling & statistical distributions | `engine/plotting.py`, `data_generation/analysis/generate_report.py` |
| `nbformat` | `>=5.10.0` | Automated Jupyter notebook schema & AST verification in tests and release gates | `scripts/verify_release.py`, `tests/notebooks/` |
| `pytest` | `>=8.0.0` | Unit, integration, V&V, Kaggle `v2.4.0`, and release-gate test runner | `tests/`, `tests/kaggle/`, `data_generation/tests/` |

*(Transitive runtime dependencies such as `llvmlite`, `contourpy`, `cycler`, `fonttools`, `kiwisolver`, `pyparsing`, `narwhals`, `python-dateutil`, `six`, `pluggy`, `iniconfig`, `Pygments`, `cloudpickle`, and `packaging` are resolved automatically by pip.)*

---

## 3. Optional Dependency Groups (`pyproject.toml`) & Kaggle Runtime Dependencies

All core simulation (`engine/`), Phase-1 Physics Pool generation, Phase-2 ML projection (`prepare-ml`), 12-gate QA audit (`audit`), solver V&V benchmarks, and release verification run out-of-the-box with `requirements.txt` (standardized on pure `pyarrow>=20.0.0` for Parquet I/O). Optional extras in [`pyproject.toml`](../../pyproject.toml) cover web EDA, HPO, development tooling, and Kaggle orchestration:

| Optional Extra / Package | Included Packages / Constraints | Imported / Required By | Install Command |
|---|---|---|---|
| `.[studio]` | `streamlit>=1.68.0`, `plotly>=5.22.0`, `pydantic>=2.7.0`, `psutil>=5.9.0` | `eda_studio/` (`pipepool-studio`), `data_generation/scenario_configurator.py`, `data_generation/analysis/dashboard.py` | `./venv/bin/python -m pip install -e ".[studio]"` |
| `.[colab]` | `optuna>=3.6.0`, `tqdm>=4.66.0` | `kaggle/lib/pipetwin_train/hpo_runner.py` (with pure-`sqlite3` fallback), `notebooks/colab_gpu_train_benchmark_v4_1.ipynb`, archived `colab_gpu_train_hpo_v4_1.ipynb` | `./venv/bin/python -m pip install -e ".[colab]"` |
| `.[dev]` | `pytest>=8.0.0`, `nbformat>=5.10.0`, `streamlit>=1.68.0`, `pydantic>=2.7.0`, `psutil>=5.9.0` | Full local development, studio & verification environment | `./venv/bin/python -m pip install -e ".[dev]"` |
| `kaggle` *(CLI)* | Official Kaggle API CLI (`~/.kaggle/kaggle.json`) | `scripts/push_kaggle_assets.sh`, `scripts/pull_kaggle_results.sh` | `./venv/bin/python -m pip install kaggle` |
| `kaggle_secrets` & `huggingface_hub` *(Kaggle optional)* | `kaggle_secrets.UserSecretsClient` (Kaggle runtime); `huggingface_hub` (optional off-Kaggle mirror) | `kaggle/lib/pipetwin_train/persistence.py` (graceful fallback when absent) | Pre-installed on Kaggle / optional `pip install huggingface_hub` |
| `duckdb` *(auxiliary)* | `duckdb` | Legacy `data_generation/analysis/{dashboard,generate_report}.py` queries | `./venv/bin/python -m pip install duckdb` |
| `jax` / `jaxlib` *(Colab GPU)* | Pre-installed on Google Colab GPU runtimes | `benchmarks/gpu_solvers.py` (`JaxBatchedSolver`), `benchmarks/scada_accuracy.py` | Pre-installed on Colab (do not overwrite CUDA wheels) |

> [!NOTE]
> `kaggle/lib/pipetwin_train/` uses only `torch>=2.1.0`, `numpy>=1.26.4`, `pyarrow>=20.0.0`, `matplotlib>=3.8.0`, Python stdlib (`sqlite3`, `urllib.request`, `multiprocessing`, `hashlib`, `json`, `csv`), and lazy optional `optuna>=3.6.0` (with `JournalStorage` or `sqlite3` WAL fallback) — zero third-party webhook SDKs or `fastparquet` dependencies.

---

## 4. Version & Compatibility Gotchas

1. **Pure PyArrow Parquet format compatibility (`pyarrow>=20.0.0`, tested on `25.0.1`):**
   - All v4.1 Physics Pool, projection, and `predictions_eval.parquet` files use `pyarrow` exclusively. `eda_studio/app.py` explicitly enforces `pyarrow >= 20.0.0` (older builds `< 20` fail reading Parquet size-statistics histograms written by PyArrow 25.x) and `streamlit >= 1.68.0` (`st.grid`, `st.menu_button`, `st.tabs(on_change=...)`); always run inside `./venv/bin/python`.
2. **`plotly>=6.0 / 7.0` deprecated colorbar `titleside` property:**
   - `engine/PVT_lookup.py` and `engine/PVT_lookup_multicomponent.py` pass `colorbar=dict(..., titleside='right')`, which Plotly 7 removed (`ValueError` during optional HTML plot generation *after* the `.npz` lookup table is already saved to disk; see [`docs/engine/pvt.md`](../engine/pvt.md)).
3. **`numpy` + `scipy` + `numba` + `joblib` pickle & JIT cache:**
   - `data/temperature_shape_model.pkl` is a pickled `scipy.interpolate._cubic.PchipInterpolator`. Upgrading `scipy` across major internal module reorganizations or changing Numba kernel signatures without clearing `engine/__pycache__/` (`.nbc`/`.nbi` files) can cause stale-bitcode errors.
4. **Headless / CI Matplotlib execution & worker thread pinning:**
   - Prefix headless test and benchmark commands with `MPLBACKEND=Agg` (e.g. `MPLBACKEND=Agg ./venv/bin/python -m pytest -q`).
   - For multi-worker Phase-1 data generation, pin native BLAS/Numba thread pools to avoid oversubscription: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.

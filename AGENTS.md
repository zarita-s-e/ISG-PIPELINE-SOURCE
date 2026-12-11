# AGENTS.md — Orientation for Coding Agents

Read this file first before inspecting or modifying **PipeTwin-450**, then follow [`docs/INDEX.md`](docs/INDEX.md) and [`specs/README.md`](specs/README.md) to the verified module-level reference and engineering specification for the subsystem you are touching.

Author & Maintainer: **Phd. PE. S. E. ZARITA**

---

## 1. System Map

```text
configs/simulation_config.json ──► engine/  (1-D transient + steady-state half-cell FVM solver, CoolProp GERG-2008 PVT .npz,
        ▲                              ▲     sparse-Jacobian BDF/Radau/RK45, Haaland friction, Saharan Two-Scale thermal, k_c/drift)
        │                              │
        └──────── data_generation/ ────┘  Phase 1: scrambled Sobol-2^m Physics Pool + 3 OOD packs (240 h @ 900 s)
                        │                 Phase 2: disposable 38-mode DST-I projections (modal_scada & modal_clean, 0 PDE reruns)
                        ▼                 Audit:   12-gate ISO/IEC 5259-2:2024 + Gate D PyTorch autograd/DataLoader
                  eda_studio/ (Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena)
                        └──► kaggle/ (pipetwin_train v2.4.0: calibration_bench/, benchmark_viz.py, M6_iukf, Dual-Timescale CUSUM + 10 queueable GPU T4 x2 kernels)
```

| Area | Source Paths | Verified Documentation & Specs |
|---|---|---|
| **Physics Engine** | `engine/` (`simulation.py`, `transient_kernels.py`, `steady_state.py`, `properties.py`, `friction.py`, `boundary_conditions.py`, `thermal_model.py`, `data_structures.py`, `PVT_lookup*.py`, `pvt_helpers.py`, `geo_kc_calibration.py`, `plotting.py`, `summary.py`, `utils.py`) | [`docs/architecture.md`](docs/architecture.md), [`docs/engine/README.md`](docs/engine/README.md) |
| **Physics Pool & ML Factory (v4.1)** | `data_generation/` (`cli.py`, `runner.py`, `sampling.py`, `events.py`, `ood_generators.py`, `quadrature.py`, `pool_io.py`, `lineage.py`, `modal.py`, `observation.py`, `prepare_ml.py`, `baselines.py`, `qa_audit.py`, `config.py`, `simulation/`, `ml_prep/`, `analysis/`, `tests/`) | [`docs/data_generation_guide.md`](docs/data_generation_guide.md), [`specs/spec_data_generation_v4_1.md`](specs/spec_data_generation_v4_1.md), [`docs/data_generation/README.md`](docs/data_generation/README.md) |
| **Visual EDA & QA Studio** | `eda_studio/` (`app.py`, `cli.py`, `io_layer.py`, `diagnostics.py`, `plots.py`, `config_schema.py`, `runner_bridge.py`, `pages_impl/*.py`) | [`docs/eda_studio_guide.md`](docs/eda_studio_guide.md), [`specs/spec_eda_qa_studio_v1.md`](specs/spec_eda_qa_studio_v1.md) |
| **Production 8k Ops & Kaggle Training** | `scripts/run_prod_8k_local.sh`, `scripts/prod8k_ops.py`, `scripts/push_kaggle_assets.sh`, `scripts/pull_kaggle_results.sh`, `scripts/run_{calibration_bench,final_benchmark_suite}.py`, `kaggle/lib/pipetwin_train/` (`v2.4.0`: `calibration_bench/`, `benchmark_viz.py`, `M6_iukf`, Dual-Timescale CUSUM), `kaggle/kernels/` (10 kernels: `hpo_*`, `train_*`, `bench_calibration_pi_gru`, `bench_final_multi_arch`), `kaggle/datasets/` | [`docs/kaggle_training_guide.md`](docs/kaggle_training_guide.md), [`kaggle/README.md`](kaggle/README.md), [`docs/pipetwin_v4_1_progression_report.md`](docs/pipetwin_v4_1_progression_report.md), [`specs/spec_kaggle_training_v1.md`](specs/spec_kaggle_training_v1.md), [`specs/spec_pipetwin_v2_3_final.md`](specs/spec_pipetwin_v2_3_final.md), [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](specs/spec_prod_8k_pipeline_colab_eda_v1.md) |
| **Automated Test Suite** | `tests/`, `tests/kaggle/`, `data_generation/tests/`, `pytest.ini` | [`docs/testing/README.md`](docs/testing/README.md) |
| **Solver V&V & Benchmarks** | `benchmarks/` (`common.py`, `cpu_profiling.py`, `cpu_solvers.py`, `gpu_solvers.py`, `run_benchmarks.py`, `run_sim_config_perf.py`, `scada_accuracy.py`, `scada_plots.py`, `engine_vv_report.json`), `scripts/run_engine_benchmarks.py` | [`docs/benchmarks_and_assurance.md`](docs/benchmarks_and_assurance.md), [`docs/benchmarks/README.md`](docs/benchmarks/README.md) |
| **Configs, Field Data & Release Gates** | `configs/`, `data/`, `lookup_tables/`, `validate_repo.py`, `scripts/verify_release.py`, `archive/`, `pyproject.toml`, `requirements.txt` | [`docs/repository/README.md`](docs/repository/README.md), [`specs/spec_release_cleanup_anonymization_v1.md`](specs/spec_release_cleanup_anonymization_v1.md) |
| **Mathematical Monograph** | `docs/latex/` (`main.tex`, `main.pdf`, `chapters/*.tex`, `appendices/*.tex`, `dg_v4_1_benchmarks_report/`, `v4_vv_audit_report/`) | [`docs/latex/main.pdf`](docs/latex/main.pdf) |

---

## 2. Where Documentation Lives

- **[`docs/00_MOC_PipeTwin_450.md`](docs/00_MOC_PipeTwin_450.md):** Master Obsidian Vault Hub linking the [Theory & Methodology Hub](docs/01_MOC_Theory_and_Methodology.md), [Verified Code-to-Doc Index](docs/02_MOC_Codebase_Index.md), active specs, `v1.0`–`v2.3` benchmark reports, and archive manifest.
- **[`docs/INDEX.md`](docs/INDEX.md):** Authoritative entry point indexing the publishable guides (including [`docs/kaggle_training_guide.md`](docs/kaggle_training_guide.md)), verified benchmark reports, module-level reference docs, and LaTeX monograph.
- **[`specs/README.md`](specs/README.md):** Index of the active v4.1 / `v2.4.0` engineering specifications (`PIPETWIN-V2.3-FINAL`, `SURROGATE-CALIB-V2.2`, `CAL-BENCH-V1.0`, `KAGGLE-TRAIN-V1.0`, `OPS-8K`, `EDA`, `DG`, `Release`, plus archived `Colab HPO`).
- **[`README.md`](README.md):** Public landing page, quantitative scorecard, installation, and copy-pasteable quickstarts.

---

## 3. Core Conventions

1. **Always run from the repository root using `./venv/bin/python`.**
   - `engine/properties.py`, `data_generation/config.py`, `data_generation/cli.py`, and `eda_studio/cli.py` resolve paths relative to `<repo_root>`.
   - For headless Matplotlib tests, set `MPLBACKEND=Agg`.
   - For multi-worker data generation, pin thread pools to `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.
2. **Unit boundaries (SI inside code/datasets vs. Plant units in SCADA CSV):**
   - **Engine, `configs/simulation_config.json`, and Phase-1/2 Parquet datasets:** strict SI (plus `bar` absolute in v4.1 Phase-1/2 pool tensors where explicitly suffixed `_bar`) — **Pa (abs)**, **K**, **kg/s**, **m**, **s** (roughness in **m** in JSON, e.g. `7.47e-5`).
   - **Anonymized SCADA CSV (`data/scada_transient_317h.csv`):** **h** (`TIME_H`), **kg/s**, **barg**, **°C**. Conversion: $P_{\text{Pa}} = (P_{\text{barg}} + 1.01325) \times 10^5$, $T_{\text{K}} = T_{^\circ\text{C}} + 273.15$.
3. **Station naming & geographical context:**
   - **Inlet Station** = pipeline inlet ($x = 0\text{ m}$, $z = 462\text{ m}$); **Outlet Station** = pipeline outlet ($x = 450{,}085\text{ m}$, $z = 751\text{ m}$).
   - Geographical & thermal domain: **Algerian Sahara** 48-inch (`1.2192 m` ID) buried natural-gas transmission trunkline. Keep neutral `Inlet` / `Outlet` station labels everywhere; never introduce proprietary operator, field, or workstation identifiers (`scripts/verify_release.py` enforces Gate R-1).
4. **Canonical v4.1 config & schema keys:**
   - `configs/simulation_config.json`: `elevation_file: "data/elevation_profile.csv"`, `inlet_file` / `outlet_file` / `tm_file: "data/scada_transient_317h.csv"`, `outlet_trip_pressure_barg: 40.0`, `drift_info.policy: "inlet"`.
   - `configs/{dg_v4_1_*,prepare_v4_1_*}.yaml`: `enable_outlet_T_deadband`, `outlet_T_deadband_K`.
   - `eda_studio/cli.py`: `PIPEPOOL_*` primary environment variables (`PIPEPOOL_PHYSICS_POOL_DIR`, `PIPEPOOL_PROJECTIONS_DIR`, `PIPEPOOL_CONFIGS_DIR`, `PIPEPOOL_DEFAULT_VIEW`) with `PIPETWIN_*` aliases (`PIPETWIN_POOL_DIR`, `PIPETWIN_PROJ_DIR`, `PIPETWIN_DEFAULT_VIEW`).
   - `engine/data_structures.py`: `OperatingConditions.outlet_trip_pressure`.
   - `engine/thermal_model.py`: `TwoScaleThermalParams.default_trunkline()`, `.inlet_harm`, `.outlet_harm`.
5. **Two-phase Physics Pool & Disposable ML Projections:**
   - **Phase 1 (`python -m data_generation generate --config configs/dg_v4_1_pilot.yaml`):** Runs scrambled Sobol-2$^m$ draws + 3 OOD packs, writing `float64` trajectories (`961` knots @ `900 s`), content-addressed `assets_lock/`, `manifest.parquet`, `rejected/rejection_ledger.parquet`, `dataset_card.json`, and `views/*.json` under `data/physics_pool*/`.
   - **Phase 2 (`python -m data_generation prepare-ml --config configs/prepare_v4_1_1h_168h.yaml --view-id ... --projection-tag ...`):** Compiles `1 h` telescoping windows (`L_H=13, L_F=168`), 38-mode DST-I interior pressure basis, Virtual SCADA (or clean oracle) observation framing, and train-only Welford `normalization.json` with **zero PDE re-runs**.
   - **Audit (`python -m data_generation audit --view-id ... --projection-tag ... --smoke-dataloader --verify-steady-branch-grad`):** Verifies all `12/12` `ISO/IEC 5259-2:2024` hard gates (exits `2` on any failure).

---

## 4. Critical Gotchas & Invariants

- **Numerical invariance anchor:** Nominal half-cell steady-state linepack at $N=40$ MUST equal **`26,777.2 t ± 0.5 t`** (`26,777.152 t` exact) and Phase-1 endpoint capacitance policy is locked to **`policy="inlet"`** ($k_c^{\text{engine}} = 0.921482$, $\varepsilon_{\text{drift}} = 1.605457\text{ kg/s}$).
- **`configs/simulation_config.json` is shared state:** `engine/`, `benchmarks/`, and `data_generation/` (`config.py`) read it as the baseline trunkline specification. Keep it immutable during tests (`validate_repo.py` verifies its SHA-256 digest before and after runs).
- **Import-time file load in `engine/properties.py`:** Importing `engine` immediately executes `joblib.load("<repo>/data/temperature_shape_model.pkl")`. Never move or rename `data/temperature_shape_model.pkl`.
- **Canonical data file schemas:**
  - `data/elevation_profile.csv`: `,x,z` header (13 block-valve waypoints from `0.0 m` / `462 m` to `450085 m` / `751 m`).
  - `data/scada_transient_317h.csv`: `TIME_H,INLET Q,INLET P,INLET T,OUTLET Q,OUTLET P,OUTLET T` header (`371` hourly rows, `TIME_H` = `0.0..370.0`, LF line endings, zero calendar dates).
- **Two-phase `NaN` viscosity pocket in shipped `.npz`:** `lookup_tables/gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz` has `0` NaNs across the operational domain `[35, 75] bar × [285, 330] K`, but contains `418` `NaN` cells in `viscosity_grid` inside the low-pressure / low-temperature hydrocarbon phase envelope ($T \le 288.78\text{ K}$ near $P \approx 39.4\text{ bar}$). Also `metadata["fluid_name"]` is `"Multi-Component Mixture"`, triggering a benign fluid-name mismatch warning on load.
- **Pure PyArrow Parquet I/O:** Use `pyarrow` (`>=20.0.0`, tested on `25.0.1`) across `data_generation/` and `eda_studio/`; never add `fastparquet`.
- **Optional packages:** `streamlit`, `pydantic`, `psutil` are optional extras (`[studio]` in `pyproject.toml`); `optuna` and `tqdm` are optional (`[colab]`).
- **Numba `@njit(cache=True)` bitcode cache:** After modifying signatures or globals in `engine/{properties,friction,steady_state,transient_kernels}.py`, clear `engine/__pycache__/` so stale bitcode does not mask changes.
- **Validation, testing & release gates:**
  - `MPLBACKEND=Agg ./venv/bin/python -m pytest` (discovers `tests/` and `data_generation/tests/` via `pytest.ini`).
  - `./venv/bin/python validate_repo.py [--skip-pytest] [--skip-e2e]`.
  - `./venv/bin/python scripts/verify_release.py --strict` (enforces Gate R-1 zero-leak anonymization, Gate R-2 regression & linepack invariance, Gate R-3 `< 5 MiB` tracked artifact cap, notebook `nbformat`/`ast` validation, and 100% Markdown relative link resolution).
- **Archived & gitignored directories:** Legacy scripts and notebooks live under `archive/legacy_scripts/` and `archive/legacy_notebooks/` (do not run destructive refactor scripts there). Generated Physics Pools (`data/physics_pool*/`), Projections (`data/projections*/`), Kaggle/Colab export bundles (`dist_kaggle/`, `dist_colab/`), and `lookup_tables/*.html` are gitignored; always write test outputs to `pytest`'s `tmp_path` or `tempfile.TemporaryDirectory()`.

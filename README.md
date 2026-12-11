# PipeTwin-450

**A High-Fidelity 1-D Compressible Natural Gas Transmission Pipeline Digital Twin, Physics Pool Factory, Visual EDA Studio & Moving Horizon Estimation (MHE) Benchmark Suite**

[![Assurance](https://img.shields.io/badge/Assurance-DNV--RP--A204%20%7C%200497%20%7C%200513%20%7C%200665-102A43?style=flat-square)](docs/benchmarks_and_assurance.md)
[![Data Quality](https://img.shields.io/badge/Data%20Quality-ISO%2FIEC%205259--2%3A2024%20(12%2F12%20PASS)-137333?style=flat-square)](docs/benchmarks_and_assurance.md)
[![V&V](https://img.shields.io/badge/V%26V-ASME%20V%26V%2020--2009%20(5%2F5%20PASS)-0B63A3?style=flat-square)](docs/benchmarks_and_assurance.md)
[![Library](https://img.shields.io/badge/pipetwin__train-v2.4.0-6D28D9?style=flat-square)](docs/pipetwin_v4_1_progression_report.md)
[![Python](https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.12-3776AB?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-D97706?style=flat-square)](LICENSE)

**PipeTwin-450** models a 48-inch (`1.2192 m` ID), `450.085 km` high-pressure natural-gas transmission trunkline traversing the **Algerian Sahara** (`462 m` Inlet elevation to `751 m` Outlet elevation). It couples an audited staggered finite-volume PDE physics engine (CoolProp GERG-2008 / HEOS thermodynamics, sparse-Jacobian implicit `BDF`/`Radau` integration, and a Two-Scale Saharan diurnal/synoptic thermal model) with a decoupled two-phase **Physics Pool & Disposable ML Projection Factory**, a local **Visual EDA & QA Sign-Off Studio**, and the **`pipetwin_train v2.4.0`** **Kaggle `GPU T4 x2` surrogate training / Iterated Huber-UKF (`M6_iukf`) / Dual-Timescale AR(1)-CUSUM + EWMA** pipeline.

- **Master Vault Hub (Obsidian / Markdown):** [`docs/00_MOC_PipeTwin_450.md`](docs/00_MOC_PipeTwin_450.md) ([Theory MOC](docs/01_MOC_Theory_and_Methodology.md) · [Codebase Index](docs/02_MOC_Codebase_Index.md))
- **v2.4.0 Architecture & v2.3 Progression:** [`docs/architecture_and_methodology.md`](docs/architecture_and_methodology.md) · [`docs/pipetwin_v4_1_progression_report.md`](docs/pipetwin_v4_1_progression_report.md) · [`docs/literature_review_and_positioning.md`](docs/literature_review_and_positioning.md)
- **Full Documentation & Specs:** [`docs/INDEX.md`](docs/INDEX.md) · [`specs/README.md`](specs/README.md) · [`AGENTS.md`](AGENTS.md)
- **Manuscripts (LaTeX / PDF):** [`docs/pipetwin_v4_1_progression_report.tex`](docs/pipetwin_v4_1_progression_report.tex) · [`docs/latex/main.pdf`](docs/latex/main.pdf)

---

## Architecture Overview

```mermaid
flowchart LR
    CFG["configs/simulation_config.json\n& configs/*_v4_1_*.yaml"] --> ENG["engine/\n1-D Half-Cell FVM PDE\nSparse BDF/Radau + GERG-2008 PVT\nTwo-Scale Saharan Thermal Model"]
    DATA["data/\nelevation_profile.csv\nscada_transient_317h.csv\ntemperature_shape_model.pkl"] --> ENG
    PVT["lookup_tables/\n50x50 GERG-2008 .npz"] --> ENG
    ENG --> P1["Phase 1: data_generation/\nScrambled Sobol-2^m Physics Pool\n(240 h @ 900 s + 3 OOD Packs)"]
    P1 --> P2["Phase 2: prepare-ml\nZero-PDE-Rerun Projections\n38-Mode DST-I + Virtual SCADA"]
    P2 --> QA["audit (ISO/IEC 5259-2)\n12 Hard Gates + Gate D Autograd"]
    P2 --> EDA["eda_studio/ (pipepool-studio)\nStreamlit + Plotly QA Workbench"]
    P2 --> KAGGLE["kaggle/ (pipetwin_train v2.4.0 + 10 T4 Kernels)\nBarotropic Mass-Skip Surrogates + M6_iukf\nParallel Optuna HPO + DDP + Dual-Timescale CUSUM"]
```

| Subsystem | Paths | Purpose | Guide |
|---|---|---|---|
| **Physics Engine** | [`engine/`](engine/) | 1-D non-isothermal compressible gas flow solver (`BDF`/`Radau`/`RK45`), half-cell endpoint control volumes, Numba `@njit` kernels, Haaland friction, `50×50` CoolProp GERG-2008 bilinear PVT lookup, PCHIP Saharan axial thermal model, and OLS $k_c$/drift calibration. | [`docs/architecture.md`](docs/architecture.md) · [`docs/engine/README.md`](docs/engine/README.md) |
| **Physics Pool & ML Factory** | [`data_generation/`](data_generation/), [`configs/`](configs/), [`scripts/run_prod_8k_local.sh`](scripts/run_prod_8k_local.sh) | Phase-1 scrambled Sobol-2$^m$ Physics Pool + 3 OOD packs, Phase-2 disposable `1 h` (`L_H=13, L_F=168`) 38-mode DST-I projections (`modal_scada` & `modal_clean`), and 12-gate `ISO/IEC 5259-2:2024` QA audits. | [`docs/data_generation_guide.md`](docs/data_generation_guide.md) |
| **Visual EDA & QA Studio** | [`eda_studio/`](eda_studio/) | Local Streamlit + Plotly workbench (`pipepool-studio`) for mass-conservation triage, 7-D hypercube coverage, 240 h trajectory/space-time inspection, forecast window A/B diffs, QA sign-off, and GPU surrogate prediction overlay. | [`docs/eda_studio_guide.md`](docs/eda_studio_guide.md) |
| **Kaggle GPU Surrogates & MHE (`pipetwin_train v2.4.0`)** | [`kaggle/`](kaggle/), [`scripts/push_kaggle_assets.sh`](scripts/push_kaggle_assets.sh), [`scripts/pull_kaggle_results.sh`](scripts/pull_kaggle_results.sh) | Modular `pipetwin_train v2.4.0` package + 10 queueable Kaggle `GPU T4` / `T4 x2` kernels (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`), analytical barotropic mass-balance skip, `M6_iukf` Iterated Huber-UKF, Dual-Timescale AR(1)-CUSUM + 24 h EWMA, parallel Optuna HPO, and multi-arch benchmarking. | [`docs/architecture_and_methodology.md`](docs/architecture_and_methodology.md) · [`docs/kaggle_training_guide.md`](docs/kaggle_training_guide.md) · [`kaggle/README.md`](kaggle/README.md) |
| **Benchmarks & Testing** | [`benchmarks/`](benchmarks/), [`tests/`](tests/) | 5-gate Engine V&V suite (`benchmarks/engine_vv_report.json`), CPU/GPU vectorization benchmarks, v4.1 & `pipetwin_train v2.4.0` acceptance (`30/30` Kaggle tests), and automated release gates. | [`docs/benchmarks_and_assurance.md`](docs/benchmarks_and_assurance.md) · [`docs/testing/README.md`](docs/testing/README.md) |

---

## Quantitative Benchmark Highlights

All metrics below are verified against [`benchmarks/engine_vv_report.json`](benchmarks/engine_vv_report.json), [`docs/dg_v4_1_benchmarks_and_logs.md`](docs/dg_v4_1_benchmarks_and_logs.md), [`docs/prod_8k_generation_report.md`](docs/prod_8k_generation_report.md), and [`docs/pipetwin_v4_1_progression_report.md`](docs/pipetwin_v4_1_progression_report.md).

![Grid Convergence and Solver Scaling](docs/figures/fig01_grid_convergence_and_solver_scaling.png)

![PVT Resolution and 371h SCADA Hindcast Ablation](docs/figures/fig02_pvt_and_scada_317h_ablation.png)

| Benchmark Dimension | Scope | Measured Result | Assurance Gate / Status |
|---|---|---|---|
| **Spatial Grid Convergence (B1)** | $N=40$ half-cell vs. $N=320$ reference | Outlet RMSE `0.000791 bar` (`583×` tighter than legacy), volume error `0.0000%`, nominal steady linepack `26,777.15 t` | **PASS** (`< 0.12 bar`, `< 1e-12` vol) |
| **Stiff ODE Solver Scaling (B2)** | $240\text{ h}$ transient, sparse `BDF`/`Radau` vs. `RK45` | $N=40$: `0.253 s` (`17.5×` speedup); $N=320$: `0.675 s` (`205.6×` speedup) | **PASS** (crossover $N^* = 3$) |
| **GERG-2008 Bilinear PVT (B3)** | `50×50` grid (`72.8 KiB`), `5,000` HEOS probes | $\partial\rho/\partial P$ $p_{99}$ error `0.00986%`, `0` NaNs on `[35, 75] bar × [285, 330] K`, `44.4 ns/node` | **PASS** (`< 0.25%` gate) |
| **371 h Field SCADA Hindcast (B4)** | `data/scada_transient_317h.csv` ablation ladder | Uncalibrated `3.42 / 3.54 bar` → Calibrated `0.114 / 0.100 bar` (Inlet / Outlet, $R^2 = 0.9990 / 0.9993$) | **PASS** (rolling 168 h Kalman `0.087 bar`) |
| **Saharan Thermal Model (B5)** | `200`-member Two-Scale ensemble & OOS Days 10–15 | Lag-0 Inlet–Outlet corr `0.624` (emp. `0.610`); OOS 90% PI coverage `93.44%`; steady-prefix $|dT/dt| = 0.0$ | **PASS** (`82–98%` PI coverage) |
| **Prod-8k Physics Pool (Phase 1)** | `8,192` Sobol (`4×2,048`) + `240` OOD ($240\text{ h}$ @ `900 s`) | `8,191/8,192` (`99.99%`) main + `240/240` (`100%`) OOD accepted; `10.48 pipe-yr/min` on 4 pinned cores | **PASS** (Gate A.1 `>= 92%`) |
| **Dual Integral Mass Balance** | All `8,431` trajectories (`8.10M` state rows) | Barotropic $\varepsilon_{\text{baro}}$ med `1.29e-7` / max `8.28e-6`; diurnal breathing $\varepsilon_{\text{breath}}$ max `2.41%` | **PASS** (`< 5e-4` / `< 2.50%`) |
| **Phase-2 Modal Projections** | `8,431` trajectories → `79,261` windows × `2` (`0` PDE reruns) | `95.4 s` SCADA / `96.7 s` Clean (`11.3 s / 1k`); 38-mode DST-I $\|\Psi^\mathsf{T}\Psi - I\|_\infty = 2.79 \times 10^{-15}$ | **PASS** (`float64` recon `7.11e-15 bar`) |
| **Gate D PyTorch & `DataLoader`** | `TorchPVTTable` (`21,203` steady win) + 4-worker loader | `m0_eos` rel err `9.87e-8`, $\|\partial P_{\text{steady}}/\partial k_c\|_\infty = 0.0$, throughput `6,512 win/s` | **PASS** (`12/12` ISO 5259-2 gates) |
| **`PI-GRU v2.3` Forward & Physics (`D-2`)** | `pipetwin_train v2.4.0` (`test`, `7,344` win + `D-2`) | `test` settled oracle **`0.0233 bar`**, `test` overall **`0.0244 bar`** (`v2.2`: `0.0326 bar`; vs. `1.354 bar` Weymouth); `D-2` **`passed = True`** ($\eta_{\text{drift}} = 0.994$, $\eta_\alpha = 0.759$, calm $k_c$ leakage `0.00211`) | **PASS** (noise floor `0.030 bar`) |
| **Online MHE (`M6_iukf`, 240 Scen)** | Iterated Huber-UKF on Kaggle Tesla T4 (`100%` conv) | **`12.9 ms`** on T4 (`~100×` faster than `M0`); settled `RMSEs`: `test_cal_80` **`0.0780 bar`**, `ood_corner_mhe` **`0.1115 bar`**, `ood_functional_zeroshot` **`0.0946 bar`** | **PASS** (`< 50 ms` cap; see [`RPT-PIPETWIN-V2.3-BENCH`](docs/pipetwin_v4_1_progression_report.md)) |
| **FDI (`D-5`, AR(1)-CUSUM + 24 h EWMA)** | `80` clean (`3,840 h`) + `3` sensor faults | Nominal **`FAR/30d = 0.19`** (`1.2%` clean freeze); fault TPR **`100% / 96% / 99%`** (`step_bias / stuck_P / stuck_T`) | **PASS** (`FAR <= 0.40`) |

See [`docs/benchmarks_and_assurance.md`](docs/benchmarks_and_assurance.md) for the Engine & ISO 5259-2 scorecard and [`docs/pipetwin_v4_1_progression_report.md`](docs/pipetwin_v4_1_progression_report.md) for the complete `v1.0 → v2.3` surrogate & online MHE ablation.

---

## Quickstart

> **Working Directory:** Run all commands from the repository root. All relative paths (`data/`, `configs/`, `lookup_tables/`) resolve against the repository root.

### 1. Environment Setup

```bash
python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt

# Optional: install Visual EDA Studio (Streamlit + Pydantic + psutil) in editable mode
./venv/bin/python -m pip install --no-deps -e .
./venv/bin/python -m pip install streamlit pydantic psutil
```

### 2. Run the 128-Scenario Pilot (`generate` → `prepare-ml` → `audit`)

Generates `128` scrambled-Sobol trajectories (`240 h` @ `900 s`) + `3×10` OOD packs, compiles a disposable `1 h` (`L_H=13, L_F=168`) 38-mode DST-I Virtual SCADA projection with zero PDE re-runs, and executes all `12/12` `ISO/IEC 5259-2:2024` gates:

```bash
# Pin BLAS/OpenMP/Numba to 1 thread per worker to prevent oversubscription
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

# Phase 1 — Generate Pilot-128 Physics Pool
./venv/bin/python -m data_generation generate \
    --config configs/dg_v4_1_pilot.yaml \
    --workers 4

# Phase 2 — Compile Disposable Virtual SCADA ML Projection (0 PDE re-runs)
./venv/bin/python -m data_generation prepare-ml \
    --config configs/prepare_v4_1_1h_168h.yaml \
    --view-id pool-v4.1-pilot \
    --projection-tag proj_1h_lh13_lf168_modal_scada

# Phase 3 — Run Full 12-Gate ISO/IEC 5259-2:2024 & Gate D Audit
./venv/bin/python -m data_generation audit \
    --view-id pool-v4.1-pilot \
    --projection-tag proj_1h_lh13_lf168_modal_scada \
    --smoke-dataloader \
    --verify-steady-branch-grad
```

To execute the full **8,192-scenario dyadic production campaign** (`modal_scada` + `modal_clean` + immutable sealing + SHA-256 Kaggle dataset staging in `dist_kaggle/`):

```bash
./scripts/run_prod_8k_local.sh --preflight-only   # Verify pre-flight guards
./scripts/run_prod_8k_local.sh                    # Full 7-stage production pipeline
```

### 3. Launch the Visual EDA & QA Studio (`pipepool-studio`)

```bash
# Inspect Pilot-128 pool & projection
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool \
    --projections-dir data/projections \
    --default-view pool-v4.1-pilot

# Or inspect the sealed Prod-8k pool
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --default-view pool-v4.1-prod-8k
```

### 4. Train & Benchmark Physics-Informed Surrogates on Kaggle `GPU T4 x2` (`pipetwin_train v2.4.0`)

1. Push the staged Prod-8k dataset (`dist_kaggle/prod8k_scada/`), shared library (`kaggle/lib/`), and queueable kernels (`kaggle/kernels/`) to Kaggle:
   ```bash
   bash scripts/push_kaggle_assets.sh --user <kaggle_username>
   ```
2. Queue the four Stage-A HPO kernels (`pipetwin-v4-1-hpo-{pi-gru,pi-lstm,fno-film,transformer}`), the four Stage-B DDP training + MHE kernels (`pipetwin-v4-1-train-*`), and the calibration/multi-arch benchmark kernels (`pipetwin-v4-1-bench-calibration-pi-gru`, `pipetwin-v4-1-bench-final-multi-arch`) on Kaggle `GPU T4 x2`.
3. Pull completed Stage-B outputs (`predictions_eval.parquet` and `eval_scorecard.json`) directly into `data/projections_prod/eval_runs/<slug>/` and inspect them against Gate C.4 causal baselines inside the EDA Studio Baseline Arena:
   ```bash
   bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <kaggle_username>
   ```
   See [`docs/kaggle_training_guide.md`](docs/kaggle_training_guide.md) and [`kaggle/README.md`](kaggle/README.md) (legacy Colab HPO guide & notebook archived under [`archive/README.md`](archive/README.md)).

### 5. Run Tests & Release Verification Gates

```bash
# Full headless test suite (Engine, Data Generation, EDA Studio, Benchmarks, Ops, Kaggle v2.4.0, Release Gates)
MPLBACKEND=Agg ./venv/bin/python -m pytest -v

# Non-intrusive repository validation & isolated E2E smoke test
./venv/bin/python validate_repo.py

# Automated release gate scanner (Zero-Leak R-1, Regression R-2, Hygiene/Links/Size R-3)
./venv/bin/python scripts/verify_release.py --strict
```

---

## Repository Map

```text
PipeTwin-450/
├── .obsidian/              # Obsidian Markdown-link vault config (useMarkdownLinks: true, relative paths)
├── engine/                 # 1-D compressible FVM PDE solver, Numba kernels, GERG-2008 PVT, thermal & calibration
├── data_generation/        # Phase-1 Physics Pool, Phase-2 38-mode DST-I projections, Virtual SCADA, 12-gate QA audit
├── eda_studio/             # Local Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena workbench
├── benchmarks/             # Upstream 5-gate Engine V&V suite, CPU/GPU solvers & verified JSON report
├── configs/                # simulation_config.json + v4.1 pilot/prod/prod8k & Phase-2 projection YAMLs
├── data/                   # elevation_profile.csv, scada_transient_317h.csv (anonymized), temperature_shape_model.pkl
├── lookup_tables/          # Shipped 50x50 GERG-2008 multicomponent PVT table (.npz)
├── kaggle/                 # pipetwin_train v2.4.0 package, private dataset manifests & 10 queueable GPU T4 kernels
├── notebooks/              # Companion benchmark notebook (legacy Colab HPO notebook archived under archive/legacy_notebooks/)
├── scripts/                # run_prod_8k_local.sh, prod8k_ops.py, push/pull_kaggle_results.sh, run_*_bench*, verify_release.py
├── tests/                  # Unit, integration, engine, data-generation, EDA studio, Kaggle v2.4.0 & release gates
├── docs/                   # Obsidian MOCs, v2.4 architecture & v2.3 progression reports, literature review, BibTeX & LaTeX
├── specs/                  # Active v4.1 / v2.4.0 engineering specifications (superseded specs archived under archive/)
├── archive/                # Provenance-tracked superseded specs, legacy reports/logs, Colab notebooks & v3.x scripts
│   ├── legacy_notebooks/
│   ├── legacy_scripts/
│   ├── reports_legacy/
│   └── specs_superseded/
├── README.md               # Project landing page
├── AGENTS.md               # Coding agent orientation & invariants
├── CHANGELOG.md            # Release milestone history
├── LICENSE                 # MIT License
├── pyproject.toml          # Unified pipetwin-450 package metadata & console entrypoints
└── requirements.txt        # Core Python dependencies (pure PyArrow; no fastparquet)
```

---

## License & Citation

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) (`Copyright (c) 2026 Phd. PE. S. E. ZARITA`).

If you use **PipeTwin-450**, its Physics Pool schema, or its MHE/surrogate benchmarks in academic or industrial work, please cite:

```bibtex
@software{zarita2026pipetwin450,
  author       = {Zarita, S. E.},
  title        = {{PipeTwin-450: 1-D Compressible Natural Gas Transmission Pipeline Digital Twin, Physics Pool Factory, and Moving Horizon Estimation Benchmark Suite}},
  year         = {2026},
  version      = {4.1.0},
  license      = {MIT},
  note         = {Phd. PE. S. E. ZARITA. Physics-informed digital twin for a 450.085 km Algerian Sahara natural gas trunkline compliant with DNV-RP-A204/0497/0513/0665 and ISO/IEC 5259-2:2024.}
}
```

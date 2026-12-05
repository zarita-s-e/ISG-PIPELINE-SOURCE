# Changelog

All notable engineering milestones for **PipeTwin-450** are documented in this file.

Author & Maintainer: **Phd. PE. S. E. ZARITA**

---

## [v4.1.1] — 2026-12 — Kaggle `GPU T4 x2` Modular Training, Parallel Optuna HPO & Remote Orchestration (`SPEC-KAGGLE-TRAIN-V1.0`)

### Added & Changed
- **Shared Kaggle Training Package (`kaggle/lib/pipetwin_train/`):** Extracted and modularized `data_loader.py`, `physics.py`, `models.py`, `persistence.py`, `telemetry.py`, `engine.py`, `hpo_runner.py`, and `mhe_eval.py` for private dataset deployment (`pipetwin-train-lib`), supporting FP16 Dual-T4 `DistributedDataParallel`, 2-worker SQLite-WAL parallel Optuna HPO, strict-`float32` `TorchPVTTable`/`DSTIReconstructor`/5-term `PhysicsInformedLoss`, L-BFGS Online MHE, Two-Layer CUSUM, dual-layer persistence (self-chaining `kernel_sources` + `ArtifactMirror`), `10.5 h` clean-exit watchdog, and zero-SDK `ntfy.sh` / Telegram webhook telemetry.
- **8 Thin Queueable Kaggle Kernels & Dataset Manifests (`kaggle/kernels/`, `kaggle/datasets/`):** Added 4 Stage-A HPO kernels (`pipetwin-v4-1-hpo-{pi-gru,pi-lstm,fno-film,transformer}`), 4 Stage-B training + MHE kernels (`pipetwin-v4-1-train-*`), and private dataset manifests (`pipetwin-v4-1-prod8k-scada`, `pipetwin-v4-1-prod8k-clean`).
- **Local-to-Kaggle CLI Automation (`scripts/`):** Updated `scripts/run_prod_8k_local.sh` and `scripts/prod8k_ops.py` (`export-kaggle-dataset`) to stage SHA-256 verified datasets into gitignored `dist_kaggle/`; added `scripts/push_kaggle_assets.sh` and `scripts/pull_kaggle_results.sh` for automated push/pull and 10-column `predictions_eval.parquet` schema validation.
- **Local EDA Studio Tab 5 Integration (`eda_studio/`):** Enhanced `discover_eval_runs()` and `baseline_arena.py` to auto-discover Kaggle `<slug>/predictions_eval.parquet` (including nested `<slug>/runs/` layouts) and sibling `eval_scorecard.json` summaries without manual renaming.
- **Archival & Docs:** Archived legacy 12-cell Colab HPO notebook to `archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb`, added `specs/spec_kaggle_training_v1.md` and `docs/kaggle_training_guide.md`, and marked `SPEC-COLAB-TRAIN-HPO-V1.0` superseded.

---

## [v4.1.0] — 2026-12 — Public Open-Source Release, Physics Pool & Production 8k Pipeline

### Added
- **Two-Phase Physics Pool & Disposable ML Projection Factory (`SPEC-DG-V4.1`):**
  - Phase-1 scrambled Sobol-2$^m$ parametric sampling over the 7-D operational/calibration hypercube $\Omega$, deterministic `ode_method="auto"` stiff-solver routing (`BDF` / `Radau`), Gauss–Legendre 16-point integral mass balance ($\varepsilon_{\text{baro}}, \varepsilon_{\text{breath}}$), and three dedicated OOD packs (`amplitude`, `corner_mhe`, `functional_zeroshot`).
  - Phase-2 zero-PDE-rerun disposable projection compiler with exact 4-step telescoping coarsening ($900\text{ s} \to 3600\text{ s}$), full-rank analytical 38-mode DST-I orthonormal interior pressure basis ($\|\Psi^\mathsf{T}\Psi - I\|_\infty = 2.79 \times 10^{-15}$), trajectory-first Virtual SCADA observation framing, and train-only Welford normalization (`84/84` exact tensor bijection).
  - Full 12-gate `ISO/IEC 5259-2:2024` / `DNV-RP-A204 / 0497 / 0513 / 0665` automated QA audit CLI (`python -m data_generation audit`), including Gate B.4 16-scenario MHE Gramian conditioning, Gate C.4 strictly causal reference baselines, and Gate D PyTorch `TorchPVTTable` autograd & 4-worker `DataLoader` verification.
- **Production 8k Dyadic Pipeline & Colab Handoff (`SPEC-OPS-8K-V1.0`):**
  - 7-stage local production orchestrator (`scripts/run_prod_8k_local.sh`, `scripts/prod8k_ops.py`) producing `8,191 / 8,192` (`99.99%`) accepted main trajectories + `240 / 240` (`100%`) OOD scenarios (`79,261` windows per projection across `modal_scada` and `modal_clean`), immutable pool sealing, and SHA-256 verified Colab handoff bundles.
  - Bounded backpressure in `data_generation/prepare_ml.py` capping Phase-2 peak RSS near `2.25 GiB` on 138 Phase-1 Parquet parts with zero swap growth.
- **Visual EDA, QA Sign-Off & Baseline Arena Studio (`SPEC-EDA-V1.0`):**
  - Local Streamlit + Plotly workbench (`eda_studio/`, CLI `pipepool-studio`) featuring 4 interactive diagnostic views (Mass Conservation, Sampling Distributions, 240 h Trajectory & Space-Time Maps, Forecast Windows), Gate A.1 / 12-gate QA sign-off panels, and Colab GPU `predictions_eval.parquet` overlay.
- **Self-Contained Colab GPU Training, HPO & Online MHE Notebooks (`SPEC-COLAB-TRAIN-HPO-V1.0`):**
  - Turnkey GPU training and resumable Optuna HPO notebooks (`notebooks/colab_gpu_train_hpo_v4_1.ipynb`, `notebooks/colab_gpu_train_benchmark_v4_1.ipynb`) covering four $\theta$-conditioned surrogate families (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`), frozen `DSTIReconstructor`, 5-term physics-informed loss, excitation-gated L-BFGS MHE, and two-layer CUSUM fault isolation.
- **Public Release Sanitization & Verification (`SPEC-REL-V4.1`):**
  - Complete anonymization of station/enterprise identifiers (`Inlet` / `Outlet` station convention across the 450.085 km Algerian Sahara trunkline), anonymized field telemetry (`data/scada_transient_317h.csv`) and elevation survey (`data/elevation_profile.csv`), MIT `LICENSE`, unified `pyproject.toml`, curated `docs/` and `specs/`, high-DPI `docs/figures/`, and automated release gate scanner (`scripts/verify_release.py`).

---

## [v4.0.0] — 2026-12 — Engine V&V Upgrade, Implicit Stiff Solvers & Two-Scale Saharan Thermal Model

### Changed & Added
- **Half-Cell Endpoint Control Volumes:** Eliminated $O(1/N)$ geometric pipe-volume over-counting (0.0000% volume error, $M_0 = 26{,}777.15\text{ t}$ at $N=40$, 583$\times$ tighter outlet pressure RMSE vs. legacy full-cell stencil).
- **Sparse-Jacobian Implicit ODE Integration:** Added Jacobian-colored `BDF` and `Radau` stiff integrators alongside `RK45`, achieving `17.5x` speedup at $N=40$ (`0.253 s` for `240 h`) and `205.6x` at $N=320$.
- **GERG-2008 Bilinear PVT Tables (`50x50`):** Verified `< 0.01%` $p_{99}$ error on $\rho$ and $\partial\rho/\partial P$ across `[35, 75] bar × [285, 330] K` at `44.4 ns/node` with zero NaNs.
- **Two-Scale Saharan Thermal Model & Causal Kalman Forecaster:** Added diurnal/synoptic stochastic boundary generator and strictly causal Kalman thermal forecaster (mean rolling 168 h outlet RMSE `0.0871 bar` vs. `0.0886 bar` oracle; OOS Days 10–15 90% PI coverage `93.44%`).
- **5-Gate Upstream Engine V&V Suite:** Formalized `scripts/run_engine_benchmarks.py` and `benchmarks/engine_vv_report.json` (`5/5` V&V gates passing; 371 h SCADA hindcast RMSE reduced from `3.54 bar` uncalibrated to `0.100 bar` calibrated).
- **Engine v4 Solver & Thermal Modes:** Added configurable ODE integrator selection (`BDF` / `Radau` / `RK45`), spatial thermal closure modes (`pchip_instant` / `pchip_damped_buried` / `isothermal_const`), and reciprocal $k_c^{\text{engine}}$ / inlet-policy drift calibration.

---

## [v3.x] — Legacy Baseline (Archived)

- Initial 1-D staggered finite-volume `RK45` gas pipeline simulator, CoolProp multicomponent PVT lookup tables, legacy FSM scenario generator, and CPU/GPU solver scaling benchmarks. Legacy root scripts and notebooks preserved under `archive/legacy_scripts/`.

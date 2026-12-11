---
id: GUIDE-DATA-GENERATION-V4.1
title: "Data Generation & Disposable ML Projection Guide (SPEC-DG-V4.1 / SPEC-OPS-8K-V1.0)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "Data Generation Guide"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/cli.py"
  - "data_generation/prepare_ml.py"
  - "data_generation/qa_audit.py"
  - "configs/dg_v4_1_pilot.yaml"
  - "configs/prepare_v4_1_1h_168h.yaml"
---

# Data Generation & Disposable ML Projection Guide (`SPEC-DG-V4.1` / `SPEC-OPS-8K-V1.0`)

**Author:** Phd. PE. S. E. ZARITA  
**Scope:** Operating the decoupled two-phase Physics Pool Factory, compiling zero-PDE-rerun 38-mode DST-I ML projections (`modal_scada` & `modal_clean`), running 12-gate `ISO/IEC 5259-2:2024` QA audits, and executing the 8k dyadic local production pipeline.

---

## 1. Two-Phase Decoupled Architecture

**PipeTwin-450 v4.1** strictly separates expensive PDE integration (**Phase 1: Physics Pool**) from fast ML dataset compilation (**Phase 2: Disposable Projections**):

| Stage | CLI Command | Inputs | Outputs | Compute Cost |
|---|---|---|---|---|
| **Phase 1: Physics Pool** | `python -m data_generation generate` | `configs/dg_v4_1_*.yaml` + locked engine assets | `float64` trajectories (`961` knots @ `900 s`), `manifest.parquet`, `rejected/rejection_ledger.parquet`, `assets_lock/`, `views/*.json` | `~41 s` (Pilot-128) / `~21.4 min` PDE wall (Prod-8k on 4 pinned cores) |
| **Phase 2: ML Projection** | `python -m data_generation prepare-ml` | Sealed/immutable Pool View + `configs/prepare_v4_1_*.yaml` | `float32` window shards (`1 h`, $L_H=13, L_F=168$), `modal_basis.npz` (38 DST-I modes), train-only `normalization.json`, `prepare_card.json` | **`0` PDE re-runs** (`2.7 s` Pilot-128 / `~95 s` Prod-8k) |
| **Phase 3: QA Audit** | `python -m data_generation audit` | Pool View + Projection directory | `qa_report.json` (`12/12` `ISO/IEC 5259-2:2024` gates, Gate B.4 MHE FD, Gate C.4 causal baselines, Gate D autograd & DataLoader) | `~52 s` (Pilot-128) / `~10–22 min` (Prod-8k) |

Because Phase 1 stores exact `float64` physical state trajectories without sensor noise or cadence decimation, researchers can compile **multiple projections** (e.g., `modal_scada` vs. `modal_clean`, different cadences, or alternative Virtual SCADA noise levels) in seconds without ever re-running the ODE solver.

---

## 2. Phase 1 — Scrambled Sobol-2$^m$ Physics Pool

### 2.1 7-D Operational & Calibration Hypercube $\Omega$

Each dyadic campaign block samples $2^m$ low-discrepancy points (`sobol_exponent_m = 7` for Pilot-128, `m = 11` per `2,048`-scenario Prod-8k block) across 7 physical dimensions:

| Parameter | Symbol | Bounds | Role in Engine / MHE |
|---|---|---|---|
| Wall roughness multiplier | $\alpha_\varepsilon$ | `[0.60, 1.60]` | Scales nominal `7.47e-5 m` roughness (identifiable at steady state) |
| Capacitance multiplier | $k_c$ | `[0.80, 1.15]` | Scales transient linepack capacitance (identifiable only under dynamic excitation) |
| Inlet meter drift prior | $\varepsilon_{\text{drift}}$ | `[-1.50, +3.00] kg/s` | Stored as Phase-1 metadata; injected in Phase-2 Virtual SCADA meter frame |
| Inlet pressure anchor | $P_{\text{anchor}}$ | `[48.0, 72.0] bar` | Pins $P_0(0)$ at pipeline inlet (`node 0`) |
| Steady baseline flow | $\dot{m}_{\text{ss}}$ | `[45.0, min(135, m_max)] kg/s` | Conditionally capped so steady outlet pressure $P_{39}^{\text{steady}}(0) \ge 38.0\text{ bar}$ |
| Seasonal thermal shift | $\Delta T_{\text{season}}$ | `[-8.0, +8.0] K` | Uniform shift on Saharan axial PCHIP profile |
| Diurnal amplitude scale | $\alpha_{T,\text{diurnal}}$ | `[0.70, 1.30]` | Scales Two-Scale Saharan diurnal harmonics for $t > 48\text{ h}$ |

### 2.2 Disturbance Families, Steady-Prefix Anchors & OOD Packs

- **6 Balanced In-Distribution Event Families:** `compressor_trip_recovery`, `diurnal_demand_swing`, `maintenance_intervention`, `packing_unpacking`, `ramp_transition`, and `step_change`.
- **Mandatory Steady-Prefix Anchor Balance:** Every split (`train` 70%, `val` 15%, `test` 15%) maintains $\ge 35\%$ scenarios with exact `48 h` steady prefix (`is_steady_prefix = True`, $\max|dP/dt| = \max|dF/dt| = \max|dT/dt| = 0.0$) to guarantee structural $k_c$ decoupling for MHE.
- **3 Dedicated Out-of-Distribution (OOD) Packs:**
  1. `ood_v4_0_amplitude`: pressures/flows extending beyond training hypercube bounds (`[37.5, 80.1] bar`).
  2. `ood_v4_0_corner_mhe`: extreme $(\alpha_\varepsilon, k_c)$ corners with full steady prefix for stress-testing online parameter estimation.
  3. `ood_v4_0_functional_zeroshot`: unseen Gaussian random field / multi-harmonic boundary schedules.

### 2.3 Dual Integral Mass Conservation (Gauss–Legendre 16-Point)

Every trajectory is audited over all `961` knots (`240 h` @ `900 s`) using 16-point Gauss–Legendre boundary quadrature (`data_generation/quadrature.py`):
- **Barotropic Continuity Closure ($\varepsilon_{\text{baro}}$):** Isolates pure numerical ODE mass conservation error (hard fail $\ge 0.05\%$; Prod-8k median `0.000013%`, max `0.00083%`).
- **Diurnal Two-Scale Breathing ($\varepsilon_{\text{breath}}$):** Bounds physical linepack thermal breathing induced by Saharan diurnal temperature swings (hard fail $\ge 2.50\%$; Prod-8k median `1.28%`, max `2.41%`).

---

## 3. Phase 2 — Disposable 38-Mode DST-I Projections

### 3.1 Telescoping Coarsening & Exact 38-Mode DST-I Basis

1. **Exact 4-Step Telescoping Averaging:** Coarsens `900 s` Phase-1 knots to `3600 s` (`1 h`) forecast cadence while preserving exact hourly mass integrals.
2. **Full-Rank Interior Modal Transform (`data_generation/modal.py`):** Subtracting the linear chord between endpoints $P_0(t)$ and $P_{39}(t)$ leaves `38` interior pressure deviations projected onto the analytical orthonormal Discrete Sine Transform Type-I (DST-I) basis $\Psi \in \mathbb{R}^{38 \times 38}$ (`mode_psi_00`..`mode_psi_37`):
   - Orthonormality error $\|\Psi^\mathsf{T}\Psi - I\|_\infty = \mathbf{2.79 \times 10^{-15}}$
   - `float64` reconstruction error = **`7.11e-15 bar`** (`float32` = `1.53e-5 bar`)
3. **Strict Causality & Observability Contract:**
   - **Allowed Model Inputs Only:** `X_hist` `(13, 6)` ($[-12\text{ h}, 0\text{ h}]$ lookback of `[P_in, m_in_obs, T_in, P_out, m_out, T_out]`), `P_0_ends` `(2,)` (origin pressures), and `U_fut` `(168, 4)` ($[+1\text{ h}, +168\text{ h}]$ future scheduled flows/temperatures).
   - **Targets & Metadata:** `P_ends_fut` `(168, 2)`, `mode_psi_00..37`, `delta_F_seg_00..38`, `mode_dP_bar`, `linepack_kg`, `m0_eos`, `a_tau` (lookback excitation energy), and `window_class` (`steady_state`, `mild_transient`, `heavy_transient`).

### 3.2 Trajectory-First Virtual SCADA vs. Clean Oracle

Two standard Phase-2 configs ship in [`configs/`](../configs/):

| Config File | Projection Tag | Observation Framing | Purpose |
|---|---|---|---|
| [`configs/prepare_v4_1_1h_168h.yaml`](../configs/prepare_v4_1_1h_168h.yaml) | `proj_1h_lh13_lf168_modal_scada` | `apply_inlet_drift=true`, `u_fut_meter_frame=true`, $\sigma_P=0.03\text{ bar}$, $\sigma_m=0.25\text{ kg/s}$, $\sigma_T=0.08\text{ K}$, `enable_outlet_T_deadband=true` (`outlet_T_deadband_K=0.43 K`) | Primary realistic SCADA & Online MHE benchmark |
| [`configs/prepare_v4_1_1h_168h_clean.yaml`](../configs/prepare_v4_1_1h_168h_clean.yaml) | `proj_1h_lh13_lf168_modal_clean` | Zero drift, zero Gaussian sensor noise, zero outlet temperature deadband | Pure-PDE architectural ablation & drift error floor quantification |

### 3.3 Train-Only Welford Normalization & Memory Backpressure

- **Zero Split Leakage:** Welford online mean/std/quantile statistics (`normalization.json`, exact `84/84` channel bijection) are accumulated strictly on `source_split = "train"`.
- **Bounded RSS (`prepare_ml.py`):** 2-part sliding-window prefetch, `BoundedSemaphore(2)` shard flush limits, and `pyarrow.default_memory_pool().release_unused()` keep Phase-2 peak RSS near `2.25 GiB` on 138 Phase-1 Parquet parts (`8,431` scenarios → `79,261` windows).

---

## 4. Operational Recipes

### 4.1 Pilot-128 End-to-End Run (~3 minutes on 4 cores)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

./venv/bin/python -m data_generation generate \
    --config configs/dg_v4_1_pilot.yaml \
    --workers 4

./venv/bin/python -m data_generation prepare-ml \
    --config configs/prepare_v4_1_1h_168h.yaml \
    --view-id pool-v4.1-pilot \
    --projection-tag proj_1h_lh13_lf168_modal_scada

./venv/bin/python -m data_generation audit \
    --view-id pool-v4.1-pilot \
    --projection-tag proj_1h_lh13_lf168_modal_scada \
    --smoke-dataloader \
    --verify-steady-branch-grad
```

### 4.2 Production 8k Dyadic Campaign (`scripts/run_prod_8k_local.sh`)

Executes 4 resumable dyadic blocks (`sobol_idx` `[0, 2048)`, `[2048, 4096)`, `[4096, 6144)`, `[6144, 8192)` + `3×80` OOD in block 0), emits cumulative views (`pool-v4.1-prod-2k`, `4k`, `8k`), compiles both `modal_scada` and `modal_clean`, runs `--production` 12-gate audits, seals the pool read-only (`chmod -R a-w`), and exports SHA-256 verified private Kaggle Dataset bundles (`prod8k_scada/` and `prod8k_clean/`) into `dist_kaggle/` via `scripts/prod8k_ops.py export-kaggle-dataset` (replacing the legacy optional `dist_colab/` export layout):

```bash
# Pre-flight validation only (thread pinning, >=10 GiB disk, clean git, validate_repo.py)
./scripts/run_prod_8k_local.sh --preflight-only

# Full 7-stage local production run (~65 min total on 4 physical cores)
./scripts/run_prod_8k_local.sh
```

---

## 5. Related Documentation & Specifications

- Active specification: [`specs/spec_data_generation_v4_1.md`](../specs/spec_data_generation_v4_1.md) & [`specs/spec_prod_8k_pipeline_colab_eda_v1.md`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md)
- Full Pilot-128 & Prod-8k benchmark evidence: [`docs/benchmarks_and_assurance.md`](benchmarks_and_assurance.md), [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md), [`docs/prod_8k_generation_report.md`](prod_8k_generation_report.md)
- Module reference: [`docs/data_generation/README.md`](data_generation/README.md) & [`docs/ml_and_analysis/README.md`](ml_and_analysis/README.md)

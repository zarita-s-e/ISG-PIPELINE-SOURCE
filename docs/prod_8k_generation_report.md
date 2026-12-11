---
id: RPT-OPS-8K-PROD
title: "SPEC-OPS-8K-V1.0 Production 8k Data Generation Report & Quantitative Benchmarks"
type: report
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/report
  - pipetwin/benchmark
  - pipetwin/training
aliases:
  - "Prod-8k Generation Report"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "scripts/run_prod_8k_local.sh"
  - "scripts/prod8k_ops.py"
  - "data_generation/qa_audit.py"
---

# `SPEC-OPS-8K-V1.0` Production 8k Data Generation Report & Quantitative Benchmarks

* **Pipeline:** PipeTwin-450 (Inlet–Outlet 450.085 km Natural Gas Transmission Pipeline, $N_{\text{nodes}} = 40$, $N_{\text{seg}} = 39$)
* **Specifications:** `SPEC-DG-V4.1` (Physics Pool & Disposable ML Projection Factory) & `SPEC-OPS-8K-V1.0` (Dyadic 8k Local Production Runner & Colab Handoff)
* **Assurance Standards:** `DNV-RP-A204`, `DNV-RP-0497`, `DNV-RP-0513`, `DNV-RP-0665`, `ISO/IEC 5259-2:2024`, `ASME V&V 20-2009`
* **Production Pool View:** `pool-v4.1-prod-8k` (scaling views: `pool-v4.1-prod-2k`, `pool-v4.1-prod-4k`, `pool-v4.1-prod-8k`; campaigns `cmp_202612_prod8k_b0`..`b3` + 3×80 OOD packs; sealed read-only)
* **Dual Phase-2 Projections:** `proj_1h_lh13_lf168_modal_scada` (Virtual SCADA observation frame) & `proj_1h_lh13_lf168_modal_clean` (Clean Physics Oracle ablation)
* **Timestamps (UTC):** Phase-1 `b0`..`b3` `2026-12-04T19:58:57Z` – `20:19:41Z` | Phase-2 Compile `20:37:33Z` / `20:39:29Z` | QA Audits `21:02:06Z` / `21:11:34Z` | Handoff Manifest `21:11:45Z`
* **Git Lineage:** Phase-1 Generation `6fa69e6e8f6770b20ae4a873da41dae54d898627` (`git_dirty = false`) | Phase-2 Compile, Audits & Handoff `a25191947785f10316697fc4a6ea4b33a5ab8078` (`git_dirty = false`, branch `feat/v4.1-prod-8k-pipeline`)

---

## Companion & Upstream Reports (Already Compiled)

This report documents the **full 8k production generation (`pool-v4.1-prod-8k`)** from persisted on-disk telemetry (`dataset_card.json`, `manifest.parquet`, `prepare_card.json`, `normalization.json`, `qa_report.json`, `prod8k_handoff_manifest.json`, and `sha256sums.txt`). Already-compiled upstream and pilot benchmark reports are referenced directly rather than duplicated:

| Existing Report / Artifact | Scope | Path |
|---|---|---|
| **Pilot-128 Benchmarks & Verbatim Logs** | `cmp_202612_pilot_s128` (`128` Sobol + `3×10` OOD), uncontended 1-core vs. 8-worker SMT probe, full verbatim test logs | [`docs/dg_v4_1_benchmarks_and_logs.md`](dg_v4_1_benchmarks_and_logs.md) & [`docs/latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf`](latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf) |
| **Upstream Engine v4.0 V&V Baseline** | 5/5 V&V gates: grid convergence ($N=20..320$), `RK45` vs. `BDF`/`Radau` scaling, GERG-2008 PVT resolution, 371 h SCADA hindcast ablation, Two-Scale thermal ensemble | [`docs/latex/v4_vv_audit_report/v4_vv_audit_report.pdf`](latex/v4_vv_audit_report/v4_vv_audit_report.pdf) & `benchmarks/engine_vv_report.json` (`sha256: 0fabdccf...`) |
| **Solver Numerical Cost & GPU Scaling** | Acoustic CFL stiffness, `@njit` CPU & batched `(B, N)` PyTorch/JAX solver margins | [`docs/benchmarks/solver_cost_and_margins.md`](benchmarks/solver_cost_and_margins.md) |
| **Production Runner & Operational Helpers** | 7-stage local pipeline, pre-flight guards, sealing, and Colab bundle exporter | [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh) & [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py) |

---

## Table of Contents

1. [Executive Summary, Environment & Cryptographic Lineage](#1-executive-summary-environment--cryptographic-lineage)
2. [`SPEC-DG-V4.1` / `SPEC-OPS-8K-V1.0` Quantitative SLA Scorecard (Pilot-128 vs. Prod-8k)](#2-spec-dg-v41--spec-ops-8k-v10-quantitative-sla-scorecard-pilot-128-vs-prod-8k)
3. [Phase-1 Production Physics Pool (`cmp_202612_prod8k_b0..b3` + 3×80 OOD)](#3-phase-1-production-physics-pool-cmp_202612_prod8k_b0b3--380-ood)
4. [Gate B.4 Excitation Energy & 16-Scenario MHE Sensitivity Audit](#4-gate-b4-excitation-energy--16-scenario-mhe-sensitivity-audit)
5. [Phase-2 Dual Projections, Backpressure Fix & Train-Only Normalization](#5-phase-2-dual-projections-backpressure-fix--train-only-normalization)
6. [Gate C.1–C.3 Causality/Observability & Dual-Projection Gate C.4 Baseline Scorecards](#6-gate-c1c3-causalityobservability--dual-projection-gate-c4-baseline-scorecards)
7. [Gate D PyTorch Parity, Steady-Branch Autograd & `DataLoader` Throughput](#7-gate-d-pytorch-parity-steady-branch-autograd--dataloader-throughput)
8. [Complete 12/12 `ISO/IEC 5259-2:2024` QA Gate Summary](#8-complete-1212-isoiec-5259-22024-qa-gate-summary)
9. [Storage Footprint, Sealed Pool, Colab Handoff & EDA Studio Readiness](#9-storage-footprint-sealed-pool-colab-handoff--eda-studio-readiness)

---

## 1. Executive Summary, Environment & Cryptographic Lineage

### 1.1 Headline Production Outcome

| Verification Dimension | Production Scope | Measured Result | Verdict |
|---|---|---|---|
| **Phase-1 Physics Pool (4 Dyadic Blocks + OOD)** | `8,192` Sobol (`4×2,048`) + `240` OOD (`3×80`), $240\text{ h}$ @ `900 s` | **`8,191 / 8,192` (`99.99%`)** main + **`240 / 240` (`100.0%`)** OOD accepted (`1` rejected); `1,285.06 s` main PDE wall (**`10.48 pipe-yr/min`** on 4 physical cores) | **PASS** |
| **Dual Integral Mass Conservation** | All `8,431` trajectories × `961` knots (`8,102,191` rows) | $\varepsilon_{\text{baro}}$ med **`1.2902e-7`**, max **`8.2784e-6`** (`< 5.0e-4`); $\varepsilon_{\text{breath}}$ med **`1.2781%`**, max **`2.4075%`** (`< 2.50%`) | **PASS** |
| **Phase-2 Dual Projections (`0` PDE re-runs)** | `8,431` scenarios → `79,261` windows × `2` projections | `modal_scada`: **`95.37 s`** (`11.31 s/1k`); `modal_clean`: **`96.73 s`** (`11.47 s/1k`); DST-I orthonormality **`2.7875e-15`** | **PASS** |
| **Gate B.4 MHE Identifiability** | `77,821` main windows + `16` stratified FD scenarios | Steady `26.03%` ($\ge 10\%$), Active `61.12%` ($\ge 50\%$), $\max|\partial P/\partial k_c|_\infty = 0.0$, pooled $\kappa_2 = \mathbf{5.6267}$ (max `51.33`, `< 500`) | **PASS** |
| **Gate D PyTorch Parity & `DataLoader`** | `21,203` steady windows + 4-worker `DataLoader` (`189,255` win) | `m0_eos` rel err **`9.8717e-8`**, $\|\partial P_{\text{steady}}/\partial k_c\|_\infty = \mathbf{0.0}$; **`6,512.3 win/s`** (`modal_scada`) & **`5,679.5 win/s`** (`modal_clean`) | **PASS** |
| **ISO/IEC 5259-2:2024 Production Audits** | Both projections (`--production`, clean git tree) | **`12/12` PASSED** on `modal_scada` (`1,343.39 s`) and **`12/12` PASSED** on `modal_clean` (`562.16 s`); `overall_qa_passed = true` | **PASS** |
| **Sealing & Colab Handoff (`dist_colab/`)** | `chmod -R a-w` pool + 2 `.tar` bundles + PVT + manifest + SHA-256 | `1.1 GiB` total (`549 MiB` SCADA + `545 MiB` Clean + `73 KiB` PVT); `sha256sum -c` **`4/4 OK`** | **PASS** |

### 1.2 Host Hardware, Runtime Stack & Operational Note (Commit `a251919`)

| Component | Verified Production Value |
|---|---|
| **CPU / Pinning** | `Intel(R) Core(TM) i5-10210U` (`4` physical cores / `8` threads); pinned `OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1`, `--workers 4`, `nice -n 5`, `systemd-inhibit`, `15 s` inter-block thermal cooldown |
| **Memory / Swap / Storage** | `7.2 GiB` RAM, `3.6 GiB` Swap; NVMe `/` (`23.9 GiB` free at start, `17 GiB` free post-export) |
| **Pinned Software Stack** | `python 3.12.3`, `numpy 1.26.4`, `scipy 1.11.4`, `numba 0.67.0`, `CoolProp 8.0.0`, `pyarrow 25.0.1`, `torch 2.15.0+cpu` |
| **Phase-1 Git Commit** | `6fa69e6e8f6770b20ae4a873da41dae54d898627` (`git_dirty = false`, `production_mode = true`) |
| **Phase-2 / Audit Git Commit** | `a25191947785f10316697fc4a6ea4b33a5ab8078` (`git_dirty = false`, `production_mode = true`) — added bounded backpressure in [`data_generation/prepare_ml.py`](../data_generation/prepare_ml.py) (2-part sliding-window prefetch in `_iter_view_trajectories_fast`, `BoundedSemaphore(2)` across `_SplitShardWriter` flushes, eager `chunks.clear()`, and `pa.default_memory_pool().release_unused()`). This resolved a global Linux OOM kill (`total-vm: 8.88 GB`) encountered during the first Phase-2 attempt on 138 Phase-1 part files, keeping steady-state Phase-2 RSS at ~`2.25 GiB` with zero swap growth and bit-for-bit identical output (`18/18` causality, pilot e2e, and ops spec tests passed prior to commit). |

### 1.3 Content-Addressed `assets_lock/` & Persisted Production Artifact Fingerprints

All four immutable engine assets in `data/physics_pool_prod/assets_lock/` matched bit-for-bit with upstream V&V digests (`QM-A0-LINEAGE` `assets_verified = 4`):

| Asset Key | Locked Filename (`data/physics_pool_prod/assets_lock/`) | Size | Full SHA-256 Digest |
|---|---|---:|---|
| `pvt_table` | `gerg2008_pvt_50x50_33ec2b8c.npz` | `74,571 B` | `33ec2b8c848320848e101f9978b90760da964675a2f272fe40a066825d828836` |
| `temperature_shape_model` | `temperature_shape_model_2d27bde0.pkl` | `878 B` | `2d27bde0f1c1da9dbe76f1582a29c9fc7777555ef25861fca2ec066053b6725a` |
| `elevation_survey` | `elevation_profile_bf706e7f.csv` | `171 B` | `bf706e7f09c20f23fd1c117124549fee37c96cdde70d13d8fdef577658448064` |
| `engine_vv_report` | `engine_vv_report_0fabdccf.json` | `49,124 B` | `0fabdccffdc246b9cb4a3f9a8ffca76022b6e42ee58bfec76e2636c38d360a72` |

**Persisted Metadata & Verification Manifest Digests:**

| Artifact Path (Local Production Output) | Size | SHA-256 (`[:16]`) | Full SHA-256 |
|---|---:|---|---|
| `data/physics_pool_prod/campaigns/cmp_202612_prod8k_b0/dataset_card.json` | `4,770 B` | `a8b24f83f18dc489` | `a8b24f83f18dc4893fc8e77cdfb30357ff23baff1e9aaae91d16f1d5fead46e6` |
| `data/physics_pool_prod/campaigns/cmp_202612_prod8k_b1/dataset_card.json` | `4,394 B` | `b9d02087d8817ff8` | `b9d02087d8817ff8bac164a7d8a83e9b037c9bdec4c614fe2823c2a36c3e2ef0` |
| `data/physics_pool_prod/campaigns/cmp_202612_prod8k_b2/dataset_card.json` | `4,397 B` | `36c9509c57509f56` | `36c9509c57509f560195d0c96aaa4486be67f865e342f05021ee30c25bba4ee2` |
| `data/physics_pool_prod/campaigns/cmp_202612_prod8k_b3/dataset_card.json` | `4,397 B` | `8b50853c43e66896` | `8b50853c43e668968fdabab05eac9c329e5c00dc9d2c2691c4cedcc279d48963` |
| `data/physics_pool_prod/pool_registry.json` | `5,195 B` | `03aa29c322b323a1` | `03aa29c322b323a13eb7d065f9e2111da912632b116e09dc2e7a307dae9414f9` |
| `data/physics_pool_prod/views/pool-v4.1-prod-2k.json` | `611 B` | `29518e6814d2613e` | `29518e6814d2613e4dd517d2c20108898bcedfeab84aa1afbf496fe2273088aa` |
| `data/physics_pool_prod/views/pool-v4.1-prod-4k.json` | `639 B` | `b8c377c40562e6e7` | `b8c377c40562e6e7e04fcb2d683b43f72470c84e012db013d402ee129c94f299` |
| `data/physics_pool_prod/views/pool-v4.1-prod-8k.json` | `695 B` | `946e345f5a9d65a5` | `946e345f5a9d65a5050628609e5a192be9b1a8a5faffed38a3d244082241fda2` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada/prepare_card.json` | `5,048 B` | `c04cc92bc2525da8` | `c04cc92bc2525da8e38be0c700eb48f921eaee3d197951109b1aff4e25169d66` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada/normalization.json` | `25,868 B` | `89936bca0e46a67b` | `89936bca0e46a67b25e3af170f57fb1d17a5bc1243eacadf4c6750aed1e8c4ed` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada/qa_report.json` | `56,773 B` | `587169edcad6ffb1` | `587169edcad6ffb1819de679db7ef851d434c19dccde3ce92f999552f5db11da` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_clean/prepare_card.json` | `5,047 B` | `3961e3c1e824d5e1` | `3961e3c1e824d5e1e5601ed7fac1276a6289805004a60b5e88889244fc874cb1` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_clean/normalization.json` | `25,862 B` | `6f363d1b86afdb5e` | `6f363d1b86afdb5edf48db3a55df0a3008f222c5a4b9e65d7941ea8df38832ab` |
| `data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_clean/qa_report.json` | `56,813 B` | `61d4467d67ae4687` | `61d4467d67ae468710031b8151ba171a021de3559fdd2ff282ad320ddf05c685` |
| [`configs/simulation_config.json`](../configs/simulation_config.json) (Verified Immutable) | `13,044 B` | `edb770d4760e4e86` | `edb770d4760e4e86f08aae848fffd4d1f2a93340ece0849c125df1933e059429` |

---

## 2. `SPEC-DG-V4.1` / `SPEC-OPS-8K-V1.0` Quantitative SLA Scorecard (Pilot-128 vs. Prod-8k)

| Benchmark Metric (`SPEC-DG-V4.1` §1.2) | Literature Range | `SPEC-DG-V4.1` Target | Hard-Fail Threshold | Pilot-128 (`8` SMT workers) | **Prod-8k (`4` Pinned Physical Cores)** | Status |
|---|---|---|---|---|---|---|
| **Rollout / Trajectory Horizon** | $10\text{ s}$ – $24\text{ h}$ | $168\text{ h}$ / $240\text{ h}$ | $< 240.0\text{ h}$ | `168 h` / `240.0 h` | **`168 h` / `240.0 h`** (`961` knots @ `900 s`) | **PASS** |
| **Parametric Scenarios & Acceptance** | $1$ – $600$ | $2^{13}=8{,}192$ + $3\times 80$ OOD | $< 92.0\%$ accepted | `128/128` (`100.0%`) + `30` OOD | **`8,191/8,192` (`99.99%`)** + **`240/240` (`100.0%`)** OOD | **PASS** |
| **Per-Worker PDE Runtime ($240\text{ h}$, Main)** | $5\text{ s}$ – $1{,}800\text{ s}$ | Med `0.28 s` (1-core) | Mean $> 0.55\text{ s}$ (1-core) | `1.1128 s` med / `1.1639 s` mean (`2.47×` SMT inflation) | **`0.5643 s` med / `0.5821 s` mean** ($p_{95}=1.0112\text{ s}$, 4-core pinned; **`1.97×` faster/worker** than 8-SMT pilot) | **PASS** |
| **Campaign PDE Throughput** | $0.05$ – $1.5\text{ pipe-yr/min}$ | $\approx 29.7\text{ pipe-yr/min}$ (8 phys. cores) | — | `5.185 pipe-yr/min` (`3.154 scen/s`, `0.317 s/scen` eff.) | **`10.48 pipe-yr/min`** (`6.375 scen/s`, **`0.1569 s/scen`** eff.; **`2.02×` pilot**, `7.0×` lit. max on 15 W laptop) | **PASS** |
| **Barotropic Closure ($\varepsilon_{\text{baro}}$)** | Unreported | Med `< 8.0e-5` (`0.008%`) | Max `>= 5.0e-4` (`0.05%`) | Med `1.168e-7`, Max `4.870e-6` | **Med `1.290e-7` (`0.000013%`), Max `8.278e-6` (`0.000828%`)** (`60×` below hard-fail) | **PASS** |
| **Diurnal Breathing ($\varepsilon_{\text{breath}}$)** | Ignored | `1.90%` – `2.20%` max | Max `>= 2.50%` | Med `1.320%`, Max `1.877%` | **Med `1.278%`, Max `2.408%`** (`< 2.50%` hard-fail across all `8,431` accepted) | **PASS** |
| **38-Mode DST-I Orthonormality** | `0.5%`–`3.0%` POD loss | `< 1e-12` | `> 1e-10` | `2.7875e-15` | **`2.7875e-15`** (exact analytical full-rank interior basis) | **PASS** |
| **Phase-2 Compile Speed (`0` PDE re-runs)** | Coupled re-run | `<= 8.0 s / 1k` | `> 30.0 s / 1k` | `17.058 s / 1k` (`2.70 s` / 158) | **`11.31 s / 1k`** (`95.37 s` SCADA) & **`11.47 s / 1k`** (`96.73 s` Clean) for `8,431` scenarios | **PASS** |
| **Gate D `TorchPVTTable` `m0_eos` Parity** | — | `< 1.0e-4` rel err | `>= 1.0e-4` | `7.449e-8` (`449` steady win) | **`9.872e-8`** (`21,203` steady win; `1,013×` tighter than threshold) | **PASS** |
| **Gate D Steady Autograd $\|\partial P/\partial k_c\|_\infty$** | — | `<= 1.0e-12` | `> 1.0e-12` | `0.0` | **`0.0`** (exact structural zero across `166` batches) | **PASS** |
| **Gate D 4-Worker `DataLoader` Throughput** | `100` – `600 win/s` | `>= 3,000 win/s` | `< 2,000 win/s` | `4,159.7 win/s` | **`6,512.3 win/s`** (`modal_scada`, `2.17×` target) & **`5,679.5 win/s`** (`modal_clean`, `1.89×` target) | **PASS** |

---

## 3. Phase-1 Production Physics Pool (`cmp_202612_prod8k_b0..b3` + 3×80 OOD)

### 3.1 Dyadic 4-Block Generation Telemetry & Scaling Views

Each block ran with `master_seed = 20261204`, `sobol_exponent_m = 11` ($2^{11}=2{,}048$), `4` pinned worker processes, and pre-flight B4 `policy="inlet"` verification (`k_c_engine_inlet = 0.921482`, `k_c_engine_split = 0.921740`, `eps_drift_inlet = 1.605457 kg/s`, `mean_station_rmse_inlet = 0.102306 bar`, wall `18.56 s`, `27` evals, converged):

| Block Campaign ID | Sobol Range | Cumulative View | Accepted / Candidates | Main PDE Wall (s) | Total Wall (s) | RT Med / Mean / $p_{95}$ (s) | $\varepsilon_{\text{baro}}$ Med / Max | $\varepsilon_{\text{breath}}$ Max |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cmp_202612_prod8k_b0` | `[0, 2048)` + `3×80` OOD | `pool-v4.1-prod-2k` | `2,047 / 2,048` (`99.95%`) + `240/240` OOD | `311.56` | `553.28` | `0.5443` / `0.5691` / `1.0187` | `1.311e-7` / `6.276e-6` | `2.395%` |
| `cmp_202612_prod8k_b1` | `[2048, 4096)` | `pool-v4.1-prod-4k` | `2,048 / 2,048` (`100.00%`) | `326.02` | `390.74` | `0.5693` / `0.5864` / `1.0110` | `1.270e-7` / `4.888e-6` | `2.408%` |
| `cmp_202612_prod8k_b2` | `[4096, 6144)` | `pool-v4.1-prod-8k` | `2,048 / 2,048` (`100.00%`) | `316.86` | `384.12` | `0.5641` / `0.5785` / `0.9683` | `1.330e-7` / `7.027e-6` | `2.208%` |
| `cmp_202612_prod8k_b3` | `[6144, 8192)` | `pool-v4.1-prod-8k` | `2,048 / 2,048` (`100.00%`) | `330.62` | `398.16` | `0.5768` / `0.5944` / `1.0352` | `1.313e-7` / `8.278e-6` | `2.317%` |
| **Main 4-Block Total** | **`[0, 8192)`** | **`pool-v4.1-prod-8k`** | **`8,191 / 8,192` (`99.99%`)** | **`1,285.06`** (`21.42 m`) | **`1,726.30`** (`28.77 m` + `45 s` cooldown) | **`0.5643` / `0.5821` / `1.0112`** | **`1.303e-7` / `8.278e-6`** | **`2.408%`** |

* **OOD Pack Generation Wall Times (executed in Block 0 on 4 pinned workers):** `ood_v4_0_amplitude`: `80/80` in `23.19 s`; `ood_v4_0_corner_mhe`: `80/80` in `36.14 s`; `ood_v4_0_functional_zeroshot`: `80/80` in `118.79 s` (combined OOD PDE wall `178.12 s`).

### 3.2 Gate A.1 — Conditional Rejection Audit (`5×5` Quintile Matrix & Rejection Ledger)

* **Overall Acceptance:** **`8,191 / 8,192` (`99.9878%`)**, threshold `>= 92.0%`.
* **Minimum Quintile-Cell Acceptance:** **`99.6951%`** (`327 / 328` in `alpha_q2_p_q1`; `24/25` cells at `100.00%`), threshold `>= 80.0%`.
* **Minimum Event-Family Acceptance:** **`99.9268%`** (`1,365 / 1,366` in `step_change`; `5/6` families at `100.00%`).
* **Sole Rejection Record (`cmp_202612_prod8k_b0/rejected/rejection_ledger.parquet`):**
  * `scenario_id = cmp_202612_prod8k_b0__s000690` (`sobol_idx = 690`, `split = train`, `stratum_key = step_change__dynamic_ramp__cold`, `is_steady_prefix = False`)
  * Parameters: $\alpha_\varepsilon = 1.0998$, $k_c = 0.8649$, $P_{\text{anchor}} = 57.355\text{ bar}$, $\dot{m}_{\text{ss}} = 101.481\text{ kg/s}$, $\Delta T_{\text{season}} = -7.130\text{ K}$, $\alpha_{T,\text{diurnal}} = 0.8263$
  * Cause: `reason_code = "BREATHING_BOUNDS"`, `eps_breath = 2.711979e-02 >= 2.500000e-02` at `t_fail_s = 864,000 s` (`runtime_s = 0.429 s`) — clean physical-envelope rejection of a cold-regime thermal-breathing tail draw; zero ODE solver failures or non-finite states across all `8,432` candidate simulations.

**`5×5` $(\alpha_\varepsilon\text{-quintile} \times P_{\text{anchor}}\text{-quintile})$ Accepted / Total Matrix:**

| $\alpha_\varepsilon$ \ $P_{\text{anchor}}$ | `p_q0` | `p_q1` | `p_q2` | `p_q3` | `p_q4` | Row Total |
|---|---:|---:|---:|---:|---:|---:|
| `alpha_q0` | `327/327` (`100%`) | `330/330` (`100%`) | `326/326` (`100%`) | `329/329` (`100%`) | `327/327` (`100%`) | **`1,639/1,639`** |
| `alpha_q1` | `329/329` (`100%`) | `324/324` (`100%`) | `328/328` (`100%`) | `327/327` (`100%`) | `329/329` (`100%`) | **`1,637/1,637`** |
| `alpha_q2` | `328/328` (`100%`) | `327/328` (`99.70%`) | `328/328` (`100%`) | `328/328` (`100%`) | `327/327` (`100%`) | **`1,638/1,639`** |
| `alpha_q3` | `328/328` (`100%`) | `329/329` (`100%`) | `329/329` (`100%`) | `325/325` (`100%`) | `328/328` (`100%`) | **`1,639/1,639`** |
| `alpha_q4` | `327/327` (`100%`) | `327/327` (`100%`) | `327/327` (`100%`) | `330/330` (`100%`) | `327/327` (`100%`) | **`1,638/1,638`** |
| **Column Total** | **`1,639/1,639`** | **`1,637/1,638`** | **`1,638/1,638`** | **`1,639/1,639`** | **`1,638/1,638`** | **`8,191/8,192`** |

### 3.3 Split Balance, Event Families, OOD Packs & Deterministic Solver Routing

Thermal regimes (`nominal = 2,731`, `warm = 2,731`, `cold = 2,729`) and pre-event history patterns (`dynamic_ramp = 4,097`, `dynamic_oscillation = 4,094`) are balanced across all 6 event families, and every split exceeds the `>= 35.0%` steady-prefix floor. Under deterministic `ode_method="auto"` routing ([`data_generation/runner.py`](../data_generation/runner.py#L1557-L1566)), L-stable `Radau` handles `ood_v4_0_corner_mhe`, $\dot{m}_{\text{ss}} < 78\text{ kg/s}$, and $\dot{m}_{\text{ss}}\alpha_\varepsilon < 95\text{ kg/s}$, while sparse-Jacobian `BDF` handles the rest:

| Group / Split / Event Family / OOD Pack | $N$ (Steady Prefix) | `BDF` / `Radau` | 4-Worker RT Med / Mean / $p_{95}$ / Max (s) | $\varepsilon_{\text{baro}}$ Med / Max | $\varepsilon_{\text{breath}}$ Med / Max | $P$ Range (bar) | $F$ Range (kg/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | `5,735` (`2,308`, `40.24%`) | `2,475` / `3,260` | `0.5637` / `0.5830` / `1.0170` / `3.7758` | `1.294e-7` / `8.278e-6` | `1.277%` / `2.408%` | `[23.48, 77.26]` | `[22.57, 168.88]` |
| `val` | `1,232` (`496`, `40.26%`) | `528` / `704` | `0.5712` / `0.5811` / `0.9662` / `1.6168` | `1.307e-7` / `6.276e-6` | `1.282%` / `2.207%` | `[23.44, 73.72]` | `[24.22, 165.11]` |
| `test` | `1,224` (`492`, `40.20%`) | `557` / `667` | `0.5561` / `0.5789` / `1.0140` / `1.5329` | `1.334e-7` / `6.800e-6` | `1.272%` / `2.395%` | `[23.71, 74.78]` | `[22.86, 171.04]` |
| **Main Subtotal (`b0..b3`)** | **`8,191`** (`3,296`, `40.24%`) | **`3,560` / `4,631`** | **`0.5643` / `0.5821` / `1.0112` / `3.7758`** | **`1.303e-7` / `8.278e-6`** | **`1.276%` / `2.408%`** | **`[23.44, 77.26]`** | **`[22.57, 171.04]`** |
| ↳ *Main routed to `BDF`* | `3,560` | `BDF` | `0.5147` / `0.5179` / `0.8448` / `3.7758` | `1.098e-6` / `8.278e-6` | `1.268%` / `2.395%` | `[23.44, 77.26]` | `[39.50, 171.04]` |
| ↳ *Main routed to `Radau`* | `4,631` | `Radau` | `0.6216` / `0.6314` / `1.0867` / `1.8073` | `9.121e-8` / `9.365e-7` | `1.284%` / `2.408%` | `[26.45, 75.61]` | `[22.57, 166.10]` |
| `compressor_trip_recovery` | `1,368` (`552`, `40.35%`) | `602` / `766` | `0.5996` / `0.6013` / `0.9341` / `3.7758` | `1.366e-7` / `3.791e-6` | `1.269%` / `2.176%` | `[23.44, 72.10]` | `[22.57, 145.00]` |
| `diurnal_demand_swing` | `1,362` (`546`, `40.09%`) | `610` / `752` | `0.7576` / `0.7813` / `1.2782` / `1.8073` | `1.362e-7` / `8.278e-6` | `1.301%` / `2.408%` | `[28.02, 73.61]` | `[24.22, 171.04]` |
| `maintenance_intervention` | `1,368` (`552`, `40.35%`) | `620` / `748` | `0.4637` / `0.4682` / `0.7498` / `1.0607` | `1.379e-7` / `4.888e-6` | `1.197%` / `2.195%` | `[23.48, 71.99]` | `[25.51, 145.00]` |
| `packing_unpacking` | `1,363` (`547`, `40.13%`) | `584` / `779` | `0.5146` / `0.5157` / `0.8422` / `1.0958` | `1.508e-7` / `7.027e-6` | `1.304%` / `2.379%` | `[31.77, 77.26]` | `[29.16, 145.00]` |
| `ramp_transition` | `1,365` (`549`, `40.22%`) | `573` / `792` | `0.6065` / `0.6157` / `0.9842` / `1.6178` | `1.121e-7` / `3.928e-6` | `1.308%` / `2.245%` | `[31.16, 72.60]` | `[27.33, 145.17]` |
| `step_change` | `1,365` (`550`, `40.29%`) | `571` / `794` | `0.5107` / `0.5110` / `0.8088` / `1.2215` | `1.257e-7` / `4.980e-6` | `1.289%` / `2.317%` | `[27.62, 75.61]` | `[31.00, 145.18]` |
| `ood_v4_0_amplitude` | `80` (`40`, `50.00%`) | `43` / `37` | `0.4461` / `0.4567` / `0.6507` / `0.7711` | `1.569e-7` / `6.710e-7` | `1.307%` / `1.972%` | `[37.48, 80.06]` | `[30.29, 145.01]` |
| `ood_v4_0_corner_mhe` | `80` (`80`, `100.00%`) | `0` / `80` | `1.2434` / `1.2039` / `1.5174` / `1.8850` | `6.878e-8` / `1.754e-7` | `1.396%` / `2.083%` | `[41.05, 75.59]` | `[39.36, 126.00]` |
| `ood_v4_0_functional_zeroshot` | `80` (`80`, `100.00%`) | `36` / `44` | `4.3082` / `5.1305` / `11.7570` / `13.8388` | `7.693e-8` / `2.773e-6` | `1.333%` / `1.847%` | `[48.88, 71.52]` | `[37.35, 146.04]` |
| **Pool Total (`pool-v4.1-prod-8k`)** | **`8,431`** (`3,496`, `41.47%`) | **`3,639` / `4,792`** | **`0.5685` / `0.6300` / `1.0721` / `13.8388`** | **`1.290e-7` / `8.278e-6`** | **`1.278%` / `2.408%`** | **`[23.44, 80.06]`** | **`[22.57, 171.04]`** |

### 3.4 7D Calibration Hypercube $\Omega$ Quantiles & Gate B.3 ODD Interior Containment

| Dimension / Derived Quantity | Configured Bounds | Main-8,191 `[min, q05, q50, q95, max]` | Train-5,735 `[q05, q50, q95]` | Gate B.3 ODD Containment |
|---|---|---|---|---|
| `alpha_eps` ($\alpha_\varepsilon$) | `[0.60, 1.60]` | `[0.6001, 0.6501, 1.1000, 1.5500, 1.6000]` | `[0.6514, 1.1011, 1.5508]` | Nominal `1.00` $\in [0.6514, 1.5508]$ (**PASS**) |
| `k_c` ($k_c$) | `[0.80, 1.15]` | `[0.8000, 0.8175, 0.9750, 1.1325, 1.1500]` | `[0.8176, 0.9769, 1.1329]` | B4 split `0.922` & inlet `0.9215` $\in [0.8176, 1.1329]$ (**PASS**) |
| `lhs_eps_drift_prior_kg_s` ($\varepsilon_{\text{drift}}$) | `[-1.50, +3.00]` kg/s | `[-1.4995, -1.2748, 0.7500, 2.7742, 2.9997]` | `[-1.2825, 0.7718, 2.7720]` | SCADA `+1.55 kg/s` $\in [-1.2825, 2.7720]$ (**PASS**) |
| `p_anchor_bar` ($P_{\text{anchor}}$) | `[48.0, 72.0]` bar | `[48.0007, 49.2007, 60.0001, 70.7983, 71.9984]` | `[49.2457, 59.9601, 70.8248]` | Inlet anchor (`node 0`) |
| `m_ss_kg_s` ($\dot{m}_{\text{ss}}$) | `[45.0, min(135, m_max)]` kg/s | `[45.0040, 49.5008, 89.9963, 130.4857, 134.9948]` | `[49.3754, 89.9665, 130.3513]` | `m_max_feasible` min `130.4507`, q05–max `135.0` |
| `dT_season_K` ($\Delta T_{\text{season}}$) | `[-8.0, +8.0]` K | `[-7.9981, -7.1997, 0.0019, 7.1987, 7.9991]` | `[-7.2043, 0.0660, 7.1965]` | Seasonal shift on `temperature_shape_model.pkl` |
| `alpha_T_diurnal` ($\alpha_{T,\text{diurnal}}$) | `[0.70, 1.30]` | `[0.7000, 0.7300, 1.0000, 1.2700, 1.3000]` | `[0.7296, 0.9975, 1.2713]` | Diurnal cycle amplitude scale ($t > 48\text{ h}$) |
| `p_out_steady_bar` ($P_{39}^{\text{steady}}(0)$) | `>= 38.0` bar floor | `[38.2247, 43.6475, 55.6356, 66.9492, 69.7278]` | `[43.7260, 55.6066, 66.9617]` | Minimum realized `38.2247 bar` (`+0.22 bar` above floor) |

* **Gate B.1 Full-Grid Vectorized Bounds (`8,431` trajectories × `961` knots = `8,102,191` rows):** `P_node_bar[0..39]` $\in [23.4443, 80.0616]\text{ bar}$ (gate `[10, 100]`), `F_seg_kg_s[0..38]` $\in [22.5666, 171.0387]\text{ kg/s}$ (gate `[-100, 200]`), $\max|dP/dt| = \mathbf{8.8418\times 10^{-4}\text{ bar/s}}$ (`56.5×` below `0.05 bar/s`), $\max|dF/dt| = \mathbf{5.0558\times 10^{-2}\text{ kg/s}^2}$ (`39.6×` below `2.0 kg/s²`), `0` non-finite values.
* **Gate B.3 Anti-Degeneracy & Steady-Prefix Stillness:** Minimum post-prefix flow excursion = **`6.50 kg/s`** (`>= 1.0 kg/s` gate across all `8,431` trajectories). Across all `3,496` `is_steady_prefix == True` trajectories: $\max|dP/dt| = 0.0\text{ bar/s}$, $\max|dF/dt| = 0.0\text{ kg/s}^2$, $\max|dT/dt| = 0.0\text{ K/s}$.

---

## 4. Gate B.4 Excitation Energy & 16-Scenario MHE Sensitivity Audit

* **Main Window Excitation Distribution (`77,821` windows across `train`/`val`/`test`):**
  * Steady-state anchors ($a(\tau) \le 10^{-12}\text{ bar}^2/\text{s}^2$): **`26.03%`** (gate `>= 10.0%` — **PASS**)
  * Active transient windows ($a(\tau) \ge 10^{-9}\text{ bar}^2/\text{s}^2$): **`61.12%`** (gate `>= 50.0%` — **PASS**)
* **Range-Normalized MHE Sensitivity Conditioning (`16` stratified scenarios across `b0..b3`, central FD $\delta = \pm 0.01$, $\tilde{J} = J\,\mathrm{diag}(1.00, 0.35)$, FD wall `30.093 s`):**
  * Steady-prefix $k_c$ decoupling: $\max\|\partial P/\partial k_c\|_\infty = \mathbf{0.0\text{ bar}}$ (gate `< 1e-5 bar` — **PASS**)
  * Steady-prefix $\alpha_\varepsilon$ identifiability: $\min\|\partial P/\partial \alpha_\varepsilon\|_2 = \mathbf{2.4836\text{ bar}}$ (gate `> 0.50 bar` — **PASS**, `5.0×` margin)
  * Active Gramian $\kappa_2(\tilde{J}^T\tilde{J})$: **pooled = `5.6267`**, **median = `12.9983`**, min = **`3.1965`**, max = **`51.3301`** (zero outliers; every single scenario `9.7×` below `500.0` ceiling — **PASS**).

| # | `scenario_id` | `event_family` | $\alpha_\varepsilon$ | $k_c$ | Steady Knots | $\|\partial P/\partial k_c\|_\infty$ (bar) | $\|\partial P/\partial \alpha_\varepsilon\|_2$ (bar) | Active Knots | $\sigma_1(\tilde{J})$ | $\sigma_2(\tilde{J})$ | $\kappa_2(\tilde{J}^T\tilde{J})$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `cmp_202612_prod8k_b0__s000511` | `compressor_trip_recovery` | `1.4427` | `1.0398` | `49` | `0.0` | `7.5990` | `26` | `12.0278` | `2.8807` | `17.4333` |
| `2` | `cmp_202612_prod8k_b1__s002596` | `diurnal_demand_swing` | `1.1080` | `0.9008` | `49` | `0.0` | `5.6008` | `147` | `11.2916` | `5.5926` | `4.0765` |
| `3` | `cmp_202612_prod8k_b1__s004062` | `maintenance_intervention` | `0.6381` | `0.9002` | `49` | `0.0` | `13.4358` | `28` | `19.5147` | `5.3458` | `13.3261` |
| `4` | `cmp_202612_prod8k_b1__s002729` | `packing_unpacking` | `0.7871` | `1.0671` | `49` | `0.0` | `3.1193` | `68` | `21.4428` | `3.1637` | `45.9385` |
| `5` | `cmp_202612_prod8k_b0__s001377` | `ramp_transition` | `0.6584` | `0.9890` | `49` | `0.0` | `11.0460` | `19` | `6.2466` | `0.9864` | `40.1072` |
| `6` | `cmp_202612_prod8k_b0__s001523` | `step_change` | `1.2725` | `1.0662` | `49` | `0.0` | `4.1098` | `7` | `2.9336` | `1.1408` | `6.6125` |
| `7` | `cmp_202612_prod8k_b3__s008021` | `compressor_trip_recovery` | `0.8988` | `1.0215` | `49` | `0.0` | `9.2679` | `20` | `10.7138` | `3.0099` | `12.6706` |
| `8` | `cmp_202612_prod8k_b2__s004920` | `diurnal_demand_swing` | `1.5351` | `0.9100` | `49` | `0.0` | `4.3336` | `147` | `7.9751` | `4.4607` | `3.1965` |
| `9` | `cmp_202612_prod8k_b3__s007590` | `maintenance_intervention` | `0.8145` | `0.9386` | `49` | `0.0` | `8.1533` | `24` | `12.3338` | `3.1602` | `15.2322` |
| `10` | `cmp_202612_prod8k_b1__s002761` | `packing_unpacking` | `0.7379` | `1.1489` | `49` | `0.0` | `5.1946` | `54` | `13.5462` | `4.3649` | `9.6314` |
| `11` | `cmp_202612_prod8k_b3__s008186` | `ramp_transition` | `0.9596` | `0.8637` | `49` | `0.0` | `3.9705` | `19` | `2.3815` | `0.8826` | `7.2801` |
| `12` | `cmp_202612_prod8k_b0__s001926` | `step_change` | `0.8382` | `0.9112` | `49` | `0.0` | `5.2550` | `34` | `13.1654` | `2.6873` | `24.0005` |
| `13` | `cmp_202612_prod8k_b3__s006489` | `compressor_trip_recovery` | `0.8150` | `1.0429` | `49` | `0.0` | `9.6807` | `30` | `14.0102` | `4.4894` | `9.7388` |
| `14` | `cmp_202612_prod8k_b2__s005031` | `diurnal_demand_swing` | `1.4843` | `1.1435` | `49` | `0.0` | `4.6279` | `139` | `7.9118` | `2.4063` | `10.8110` |
| `15` | `cmp_202612_prod8k_b2__s005434` | `maintenance_intervention` | `0.9463` | `0.8273` | `49` | `0.0` | `7.9095` | `21` | `13.7331` | `2.9933` | `21.0492` |
| `16` | `cmp_202612_prod8k_b2__s005491` | `packing_unpacking` | `1.2806` | `1.1385` | `49` | `0.0` | `2.4836` | `55` | `14.1605` | `1.9765` | `51.3301` |

---

## 5. Phase-2 Dual Projections, Backpressure Fix & Train-Only Normalization

### 5.1 Dual Projection Configuration & Split × Window-Class Breakdown

Both projections compile the exact same `8,431` Phase-1 trajectories (`0` PDE re-runs, `3600 s` telescoping cadence, $L_H=13$, $L_F=168$, `stride_train = 6 h`, `stride_eval = 12 h`, 38-mode `dst_i_orthonormal` basis with $\|\Psi^T\Psi - I\|_\infty = 2.7875\times 10^{-15}$, Zstd level 1, `row_group_size = 512`):

* **`proj_1h_lh13_lf168_modal_scada`** ([`configs/prepare_v4_1_1h_168h.yaml`](../configs/prepare_v4_1_1h_168h.yaml)): Trajectory-first Virtual SCADA (`apply_inlet_drift = true`, `u_fut_meter_frame = true`, $\sigma_P=0.03\text{ bar}$, $\sigma_m=0.25\text{ kg/s}$, $\sigma_T=0.08\text{ K}$, Outlet temperature deadband `0.43 K`). Compile wall: **`95.37 s`** (`11.31 s / 1k` scenarios).
* **`proj_1h_lh13_lf168_modal_clean`** ([`configs/prepare_v4_1_1h_168h_clean.yaml`](../configs/prepare_v4_1_1h_168h_clean.yaml)): Pure-PDE clean oracle ablation (`apply_inlet_drift = false`, `u_fut_meter_frame = false`, zero noise/deadband). Compile wall: **`96.73 s`** (`11.47 s / 1k` scenarios).

| Split | Scenarios | Shards | Total Windows | `steady_state` ($a(\tau)\le 10^{-12}$) | `mild_transient` | `heavy_transient` ($a(\tau)\ge 5\times 10^{-9}$) | SCADA Shards Size | Clean Shards Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | `5,735` | `16` | `63,085` | `16,255` (`25.77%`) | `30,084` (`47.69%`) | `16,746` (`26.54%`) | `376.19 MiB` | `373.94 MiB` |
| `val` | `1,232` | `2` | `7,392` | `2,010` (`27.19%`) | `3,475` (`47.01%`) | `1,907` (`25.80%`) | `79.18 MiB` | `78.75 MiB` |
| `test` | `1,224` | `2` | `7,344` | `1,992` (`27.12%`) | `3,484` (`47.44%`) | `1,868` (`25.44%`) | `78.67 MiB` | `78.24 MiB` |
| `ood_v4_0_amplitude` | `80` | `1` | `480` | `306` (`63.75%`) | `154` (`32.08%`) | `20` (`4.17%`) | `4.90 MiB` | `4.84 MiB` |
| `ood_v4_0_corner_mhe` | `80` | `1` | `480` | `320` (`66.67%`) | `37` (`7.71%`) | `123` (`25.63%`) | `4.54 MiB` | `4.47 MiB` |
| `ood_v4_0_functional_zeroshot` | `80` | `1` | `480` | `320` (`66.67%`) | `154` (`32.08%`) | `6` (`1.25%`) | `4.65 MiB` | `4.59 MiB` |
| **Total** | **`8,431`** | **`23`** | **`79,261`** | **`21,203` (`26.75%`)** | **`37,388` (`47.17%`)** | **`20,670` (`26.08%`)** | **`548.13 MiB`** (`7.08 KiB/win`) | **`544.83 MiB`** (`7.04 KiB/win`) |

### 5.2 Train-Only Welford Normalization Statistics (`normalization.json`, `63,085` Train Windows, `84/84` Bijection)

Both projections passed Gate C.3 with `source_split = "train"`, exact `84/84` key bijection, finite statistics, and identical global minimum std **`1.464948e-04`** (`mode_psi_25`, `146.5×` above the `1e-6` floor). Clean targets (`P_ends_fut`, `mode_dP_bar`, `m0_eos`, `linepack_kg`, `mode_psi_00..37`, `delta_F_seg_00..38`) are identical across both projections, while `X_hist`/`U_fut` inlet flow mean shifts by **`+0.756 kg/s`** in `modal_scada` (exact match to the `[-1.50, +3.00] kg/s` uniform prior mean `+0.75 kg/s`!):

| Tensor Key | Channel | `modal_scada` Mean ± Std | `modal_scada` `[min, p01, p99, max]` | `modal_clean` Mean ± Std | Sample Count |
|---|---|---:|---|---:|---:|
| `X_hist` | `P_in` | `58.8478 ± 6.7581` | `[33.7455, 44.7798, 71.3220, 75.1914]` | `58.8477 ± 6.7581` | `820,105` |
| `X_hist` | `m_in_obs` | `86.4030 ± 28.3229` | `[21.6931, 33.7910, 142.3187, 152.0391]` | `85.6466 ± 28.2974` | `820,105` |
| `X_hist` | `T_in` | `319.1441 ± 4.8883` | `[305.1542, 309.8909, 328.1643, 333.1575]` | `319.1441 ± 4.8872` | `820,105` |
| `X_hist` | `P_out` | `54.4560 ± 7.2706` | `[26.4634, 39.4919, 67.9726, 70.4968]` | `54.4559 ± 7.2704` | `820,105` |
| `X_hist` | `m_out` | `89.5705 ± 26.9179` | `[24.9297, 42.1716, 140.2705, 168.8992]` | `89.5703 ± 26.9163` | `820,105` |
| `X_hist` | `T_out` | `291.0077 ± 4.6953` | `[280.4548, 282.6198, 299.0590, 301.7616]` | `291.0081 ± 4.6973` | `820,105` |
| `P_0_ends` | `P_in_t0` | `58.6234 ± 6.7444` | `[34.0282, 43.2844, 71.4010, 75.1914]` | `58.6232 ± 6.7444` | `63,085` |
| `P_0_ends` | `P_out_t0` | `54.2430 ± 7.2741` | `[26.5324, 37.1737, 68.0640, 70.4593]` | `54.2428 ± 7.2739` | `63,085` |
| `U_fut` | `m_in_sched_fut` | `89.7219 ± 27.6745` | `[22.3370, 36.2651, 141.0880, 152.2534]` | `88.9656 ± 27.6451` | `10,598,280` |
| `U_fut` | `T_in_sched_fut` | `319.1450 ± 4.9725` | `[305.0207, 309.5295, 329.1551, 333.1925]` | `319.1450 ± 4.9725` | `10,598,280` |
| `U_fut` | `m_out_sched_fut` | `89.4326 ± 27.5391` | `[24.6407, 37.9603, 141.9734, 168.7984]` | `89.4326 ± 27.5391` | `10,598,280` |
| `U_fut` | `T_out_sched_fut` | `291.0055 ± 4.7249` | `[280.2384, 282.5779, 299.7478, 302.1000]` | `291.0055 ± 4.7249` | `10,598,280` |
| `P_ends_fut` | `P_in_true` | `58.0435 ± 6.9461` | `[33.6964, 40.9879, 71.3262, 77.2467]` | *identical* | `10,598,280` |
| `P_ends_fut` | `P_out_true` | `53.4719 ± 7.6487` | `[23.4843, 34.2840, 67.8568, 71.3973]` | *identical* | `10,598,280` |
| `mode_dP_bar` | scalar | `4.5716 ± 2.0184` | `[1.4048, 1.8025, 9.9971, 13.8103]` | *identical* | `10,598,280` |
| `m0_eos` | scalar (kg) | `21,206,570.5 ± 3,659,739.5` | `[9.586e6, 13.692e6, 29.722e6, 32.449e6]` | *identical* | `63,085` |
| `linepack_kg` | scalar (kg) | `20,930,196.8 ± 3,744,456.1` | `[9.440e6, 13.350e6, 29.747e6, 32.670e6]` | *identical* | `10,598,280` |
| `mode_psi_00` | max-std interior mode | `2.803296 ± 5.550859e-01` | `[-0.1733, 1.3069, 4.2767, 6.2620]` | *identical* | `10,598,280` |
| `mode_psi_25` | min-std interior mode | `-0.000233 ± 1.464948e-04` | `[-0.000565, -0.000482, 0.000202, 0.000622]` | *identical* | `10,598,280` |
| `delta_F_seg_00` | max-std segment $\Delta F$ | `-0.2234 ± 5.0872` | `[-32.5349, -15.7426, 13.4577, 20.2898]` | *identical* | `10,598,280` |
| `delta_F_seg_21` | min-std segment $\Delta F$ | `-0.0044 ± 1.2393` | `[-26.9492, -3.5778, 3.4303, 30.1004]` | *identical* | `10,598,280` |

---

## 6. Gate C.1–C.3 Causality/Observability & Dual-Projection Gate C.4 Baseline Scorecards

### 6.1 Gates C.1, C.2 & C.3 Verification (Identical Pass on Both Projections)

* **Gate C.1 (`QM-C1-CAUSALITY`):** Pairwise disjoint `scenario_id` and `seed_hex` across all `6` splits (`79,261` windows checked); strict temporal separation ($\max t_{\text{hist}} = t_0 < \min t_{\text{fut}} = t_0 + 3600\text{ s}$); `max_p0_ends_consistency_err = 0.0`; synthetic future perturbation proof (`t0_s = 172,800 s`, $\Delta \dot{m} = +10.0\text{ kg/s}$ across `7` windows) yielded `max_abs_diff_X_hist = 0.0`, `max_abs_diff_P_0_ends = 0.0`, `max_abs_diff_U_fut = 10.0`.
* **Gate C.2 (`QM-C2-OBSERVABILITY`):** Model input allowlist enforced (`['X_hist', 'P_0_ends', 'U_fut']`, 6 SCADA channels in `X_hist`); negative `ObservabilityLeakageError` guard verified.
* **Gate C.3 (`QM-C3-NORMALIZATION`):** Exact `84/84` bijection, train-only Welford statistics, `global_min_std = 1.464948e-04 > 1e-6`.

### 6.2 Gate C.4 — SCADA vs. Clean Oracle Headline Comparison (`16,176` Held-Out Eval Windows per Projection)

Comparing `modal_scada` (`wall = 703.24 s`) against `modal_clean` (`wall = 361.40 s`) directly quantifies the irreducible observation/inlet-drift error floor for non-adaptive causal physics baselines (`causal_steady_weymouth` drops `-61%` to `-72%` in RMSE when meter drift/noise is removed, while `persistence` is invariant):

| Eval Split ($N_{\text{win}}$) | `persistence` SCADA / Clean (bar) | `damped_linear_extrap` SCADA / Clean (bar) | `causal_steady_weymouth` SCADA (bar) | `causal_steady_weymouth` Clean (bar) | Drift + SCADA Penalty ($\Delta$ RMSE) |
|---|---:|---:|---:|---:|---:|
| `val` (`7,392`) | `2.7670` / `2.7669` | `2.7314` / `2.7301` | **`1.3367`** | **`0.5153`** | `+0.8213 bar` (`-61.4%` clean) |
| `test` (`7,344`) | `2.7050` / `2.7048` | `2.6823` / `2.6807` | **`1.3538`** | **`0.5044`** | `+0.8493 bar` (`-62.7%` clean) |
| `ood_v4_0_amplitude` (`480`) | `1.1685` / `1.1682` | `1.3633` / `1.3589` | **`1.3235`** | **`0.4175`** | `+0.9060 bar` (`-68.5%` clean) |
| `ood_v4_0_corner_mhe` (`480`) | `3.7364` / `3.7365` | `4.2221` / `4.2216` | **`2.0613`** | **`0.7727`** | `+1.2887 bar` (`-62.5%` clean) |
| `ood_v4_0_functional_zeroshot` (`480`) | `0.3740` / `0.3722` | `0.4905` / `0.4761` | **`1.3640`** | **`0.3770`** | `+0.9870 bar` (`-72.4%` clean) |

### 6.3 Full Stratified Gate C.4 Scorecard — `proj_1h_lh13_lf168_modal_scada`

| Split | Baseline | Window Class | $N_{\text{win}}$ | RMSE (bar) | MAE (bar) | $p_{95}$ (bar) | $P_{\text{in}}$ RMSE (bar) | $P_{\text{out}}$ RMSE (bar) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `persistence` | `overall` | `7,392` | `2.7670` | `1.9013` | `5.9311` | `2.6443` | `2.8844` |
| `val` | `persistence` | `steady_state` / `mild` / `heavy` | `2,010` / `3,475` / `1,907` | `2.3126` / `2.7555` / `3.1943` | `1.5281` / `1.8015` / `2.4766` | `5.1049` / `6.2360` / `6.2639` | `2.2520` / `2.6414` / `3.0075` | `2.3717` / `2.8651` / `3.3707` |
| `val` | `causal_steady_weymouth` | `overall` | `7,392` | **`1.3367`** | `0.9939` | `2.8496` | `1.3152` | `1.3578` |
| `val` | `causal_steady_weymouth` | `steady_state` / `mild` / `heavy` | `2,010` / `3,475` / `1,907` | `1.2888` / `1.3525` / `1.3571` | `0.9455` / `1.0078` / `1.0196` | `2.7699` / `2.8843` / `2.8657` | `1.2740` / `1.3374` / `1.3174` | `1.3034` / `1.3674` / `1.3958` |
| `val` | `damped_linear_extrap` | `overall` | `7,392` | `2.7314` | `1.9007` | `5.8278` | `2.6336` | `2.8259` |
| `val` | `damped_linear_extrap` | `steady_state` / `mild` / `heavy` | `2,010` / `3,475` / `1,907` | `2.3148` / `2.5650` / `3.3591` | `1.5395` / `1.7397` / `2.5747` | `5.1069` / `5.5262` / `6.7594` | `2.2542` / `2.4646` / `3.2343` | `2.3739` / `2.6617` / `3.4794` |
| `test` | `persistence` | `overall` | `7,344` | `2.7050` | `1.8662` | `5.9219` | `2.5876` | `2.8176` |
| `test` | `persistence` | `steady_state` / `mild` / `heavy` | `1,992` / `3,484` / `1,868` | `2.4347` / `2.6715` / `3.0225` | `1.5379` / `1.7682` / `2.3990` | `5.7195` / `6.0299` / `5.9075` | `2.3655` / `2.5657` / `2.8425` | `2.5021` / `2.7732` / `3.1923` |
| `test` | `causal_steady_weymouth` | `overall` | `7,344` | **`1.3538`** | `1.0023` | `2.9191` | `1.3332` | `1.3740` |
| `test` | `causal_steady_weymouth` | `steady_state` / `mild` / `heavy` | `1,992` / `3,484` / `1,868` | `1.3284` / `1.3681` / `1.3536` | `0.9603` / `1.0217` / `1.0110` | `2.9167` / `2.9251` / `2.9113` | `1.3022` / `1.3545` / `1.3260` | `1.3541` / `1.3816` / `1.3807` |
| `test` | `damped_linear_extrap` | `overall` | `7,344` | `2.6823` | `1.8702` | `5.8454` | `2.5902` | `2.7713` |
| `test` | `damped_linear_extrap` | `steady_state` / `mild` / `heavy` | `1,992` / `3,484` / `1,868` | `2.4366` / `2.4957` / `3.2152` | `1.5497` / `1.7216` / `2.4889` | `5.7068` / `5.3292` / `6.4797` | `2.3668` / `2.4000` / `3.1080` | `2.5045` / `2.5878` / `3.3190` |
| `ood_v4_0_amplitude` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | `1.1685` (`1.1206`/`0.9175`/`2.6595`) | `0.7722` | `2.8266` | `1.1654` | `1.1715` |
| `ood_v4_0_amplitude` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | `1.3235` (`1.3330`/`1.3006`/`1.3518`) | `0.9795` | `2.9061` | `1.3173` | `1.3297` |
| `ood_v4_0_amplitude` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | `1.3633` (`1.1278`/`1.2152`/`3.7115`) | `0.9030` | `3.3373` | `1.3748` | `1.3518` |
| `ood_v4_0_corner_mhe` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | `3.7364` (`3.0881`/`2.7211`/`5.2386`) | `2.8447` | `7.4476` | `3.6786` | `3.7933` |
| `ood_v4_0_corner_mhe` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | **`2.0613`** (`1.9709`/`2.1011`/`2.2691`) | `1.6402` | `4.0411` | `2.0643` | `2.0584` |
| `ood_v4_0_corner_mhe` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | `4.2221` (`3.0887`/`3.3922`/`6.4253`) | `3.1656` | `8.5718` | `4.1741` | `4.2696` |
| `ood_v4_0_functional_zeroshot` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | **`0.3740`** (`0.3090`/`0.4754`/`0.5442`) | `0.2480` | `0.7722` | `0.3821` | `0.3657` |
| `ood_v4_0_functional_zeroshot` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | `1.3640` (`1.3632`/`1.3780`/`0.9933`) | `1.0063` | `2.9119` | `1.3478` | `1.3800` |
| `ood_v4_0_functional_zeroshot` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | `0.4905` (`0.3253`/`0.6822`/`1.2870`) | `0.3195` | `1.0584` | `0.4889` | `0.4920` |

### 6.4 Full Stratified Gate C.4 Scorecard — `proj_1h_lh13_lf168_modal_clean` (Clean Oracle)

| Split | Baseline | Window Class | $N_{\text{win}}$ | RMSE (bar) | MAE (bar) | $p_{95}$ (bar) | $P_{\text{in}}$ RMSE (bar) | $P_{\text{out}}$ RMSE (bar) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `7,392` (`2,010`/`3,475`/`1,907`) | `2.7669` (`2.3122`/`2.7554`/`3.1946`) | `1.8999` | `5.9353` | `2.6445` | `2.8840` |
| `val` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `7,392` (`2,010`/`3,475`/`1,907`) | **`0.5153`** (`0.4181`/`0.5320`/`0.5740`) | `0.3895` | `1.0289` | `0.5007` | `0.5296` |
| `val` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `7,392` (`2,010`/`3,475`/`1,907`) | `2.7301` (`2.3122`/`2.5631`/`3.3593`) | `1.8944` | `5.8415` | `2.6327` | `2.8241` |
| `test` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `7,344` (`1,992`/`3,484`/`1,868`) | `2.7048` (`2.4348`/`2.6709`/`3.0224`) | `1.8646` | `5.9218` | `2.5873` | `2.8173` |
| `test` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `7,344` (`1,992`/`3,484`/`1,868`) | **`0.5044`** (`0.4152`/`0.5204`/`0.5579`) | `0.3846` | `1.0134` | `0.4922` | `0.5163` |
| `test` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `7,344` (`1,992`/`3,484`/`1,868`) | `2.6807` (`2.4348`/`2.4926`/`3.2158`) | `1.8628` | `5.8495` | `2.5892` | `2.7690` |
| `ood_v4_0_amplitude` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | `1.1682` (`1.1198`/`0.9171`/`2.6634`) | `0.7695` | `2.8211` | `1.1643` | `1.1721` |
| `ood_v4_0_amplitude` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | **`0.4175`** (`0.3802`/`0.4790`/`0.4526`) | `0.3198` | `0.8547` | `0.4100` | `0.4248` |
| `ood_v4_0_amplitude` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`306`/`154`/`20`) | `1.3589` (`1.1198`/`1.2101`/`3.7223`) | `0.8910` | `3.3506` | `1.3673` | `1.3504` |
| `ood_v4_0_corner_mhe` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | `3.7365` (`3.0876`/`2.7196`/`5.2400`) | `2.8428` | `7.4461` | `3.6787` | `3.7935` |
| `ood_v4_0_corner_mhe` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | **`0.7727`** (`0.6493`/`0.5833`/`1.0633`) | `0.5770` | `1.5873` | `0.7663` | `0.7789` |
| `ood_v4_0_corner_mhe` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`37`/`123`) | `4.2216` (`3.0876`/`3.3825`/`6.4271`) | `3.1592` | `8.5585` | `4.1746` | `4.2682` |
| `ood_v4_0_functional_zeroshot` | `persistence` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | **`0.3722`** (`0.3074`/`0.4734`/`0.5383`) | `0.2443` | `0.7698` | `0.3811` | `0.3631` |
| `ood_v4_0_functional_zeroshot` | `causal_steady_weymouth` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | `0.3770` (`0.3260`/`0.4666`/`0.3369`) | `0.2914` | `0.7491` | `0.3733` | `0.3806` |
| `ood_v4_0_functional_zeroshot` | `damped_linear_extrap` | `overall` (`ss`/`mild`/`hvy`) | `480` (`320`/`154`/`6`) | `0.4761` (`0.3074`/`0.6704`/`1.2466`) | `0.2990` | `1.0347` | `0.4798` | `0.4723` |

---

## 7. Gate D PyTorch Parity, Steady-Branch Autograd & `DataLoader` Throughput

| Gate D Verification Check | `modal_scada` Measured | `modal_clean` Measured | Spec Threshold | Verdict |
|---|---|---|---|---|
| **`QM-D1` Steady / Prefix Windows Audited** | `21,203` (`20,908` prefix, `166` batches) | `21,203` (`20,908` prefix, `166` batches) | All $a(\tau)\le 10^{-12}$ | **PASS** |
| **`QM-D1` `TorchPVTTable` `m0_eos` Max Rel Err** | **`9.871688e-08`** | **`9.871688e-08`** | `< 1.0e-4` | **PASS** (`1,013×` margin) |
| **`QM-D1` `TorchSteadyMomentumSolver` Prefix `m0_eos` Err** | **`9.866769e-08`** | **`9.866769e-08`** | `< 1.0e-4` | **PASS** |
| **`QM-D1` All-$a(\tau)=0$ Solver `m0_eos` Rel Err** | `5.933510e-05` | `5.933510e-05` | Informational | **PASS** |
| **`QM-D1` Autograd $\|\partial P_{\text{steady}}/\partial k_c\|_\infty$** | **`0.0`** | **`0.0`** | `<= 1.0e-12` | **PASS** |
| **`QM-D1` Autograd $\|\partial P_{\text{steady}}/\partial \alpha_\varepsilon\|_\infty$** | `37.1546 bar` | `37.1546 bar` | Non-zero physical grad | **PASS** |
| **`QM-D2` 4-Worker `DataLoader` (`batch_size=256`, `3` epochs = `189,255` win)** | **`6,512.3 win/s`** (`29.061 s`) | **`5,679.5 win/s`** (`33.322 s`) | Hard `>= 2,000`, Target `>= 3,000` | **PASS** (`2.17×` / `1.89×` target) |

---

## 8. Complete 12/12 `ISO/IEC 5259-2:2024` QA Gate Summary

Both production audits ran with `--smoke-dataloader --verify-steady-branch-grad --production` and exited with `exit_code = 0`, `overall_passed = true`, `failed_gates = []`:

| Metric ID | Gate | `modal_scada` Measured | `modal_clean` Measured | Threshold | Verdict |
|---|---|---|---|---|---|
| `QM-A0-LINEAGE` | `Pillar_A_Lineage` | `git_sha=a2519194...`, `assets=4`, `dirty=false` | `git_sha=a2519194...`, `assets=4`, `dirty=false` | `4` assets, clean git | **PASS** |
| `QM-A1-OVERALL-ACC` | `Gate_A1_Rejection_Bias` | `overall=0.99988`, `min_cell=0.99695`, `min_fam=0.99927` | *identical (shared Phase 1)* | `>= 0.92` / `>= 0.80` | **PASS** |
| `QM-B1-STATE-BOUNDS` | `Gate_B1_State_Slew_Bounds` | `max_dp_dt=8.842e-4`, `max_df_dt=5.056e-2` | *identical* | `<= 0.05` / `<= 2.0` | **PASS** |
| `QM-B2-MASS-CLOSURE` | `Gate_B2_Mass_Balance` | `med_baro=1.290e-7`, `max_baro=8.278e-6`, `max_breath=0.02408` | *identical* | `< 5e-4` / `< 0.025` | **PASS** |
| `QM-B3-ANTI-DEGEN-ODD` | `Gate_B3_AntiDegeneracy_ODD` | `min_dm=6.5`, `max_still_dp_dt=0.0`, `4/4` ODD | *identical* | `>= 1.0`, `[q05, q95]` | **PASS** |
| `QM-B4-MHE-IDENTIFIABILITY` | `Gate_B4_MHE_Conditioning` | `steady=0.2603`, `active=0.6112`, `dP/dkc=0.0`, `cond_2=5.627` | *identical* | `>= 0.1`, `>= 0.5`, `<= 500` | **PASS** |
| `QM-C1-CAUSALITY` | `Gate_C1_Zero_Leakage_Causality` | `diff_X_hist=0.0`, `diff_P0=0.0`, disjoint `6/6` | `diff_X_hist=0.0`, `diff_P0=0.0`, disjoint `6/6` | Exact `0.0`, disjoint | **PASS** |
| `QM-C2-OBSERVABILITY` | `Gate_C2_SCADA_Allowlist` | `['X_hist', 'P_0_ends', 'U_fut']` | `['X_hist', 'P_0_ends', 'U_fut']` | Allowlist + neg. guard | **PASS** |
| `QM-C3-NORMALIZATION` | `Gate_C3_Normalization_Bijection` | `train`, `min_std=1.465e-4`, `84/84` exact | `train`, `min_std=1.465e-4`, `84/84` exact | `train`, `> 1e-6`, exact | **PASS** |
| `QM-C4-BASELINES` | `Gate_C4_Causal_Baselines` | All finite (`wall=703.24 s`) | All finite (`wall=361.40 s`) | All finite | **PASS** |
| `QM-D1-STEADY-AUTOGRAD` | `Gate_D_Steady_Branch_Autograd` | `m0_err=9.872e-8`, `grad_kc=0.0` | `m0_err=9.872e-8`, `grad_kc=0.0` | `< 1e-4` / `<= 1e-12` | **PASS** |
| `QM-D2-DATALOADER` | `Gate_D_DataLoader_Throughput` | **`6,512.3 win/s`** | **`5,679.5 win/s`** | `>= 2,000` (target `3,000`) | **PASS** |

---

## 9. Storage Footprint, Sealed Pool, Colab Handoff & EDA Studio Readiness

### 9.1 End-to-End Storage Breakdown

| Storage Layer | Files | Format / Compression | Total Size | Average Density |
|---|---:|---|---:|---:|
| **Phase-1 Main Trajectories (`b0..b3`, `8,191` × `961` rows, `float64`)** | `132` | PyArrow Zstd + `BYTE_STREAM_SPLIT` | `5,202,128,311 B` (`4.84 GiB`) | `620.2 KiB / scenario` |
| **Phase-1 OOD Trajectories (`3×80` × `961` rows, `float64`)** | `6` | PyArrow Zstd + `BYTE_STREAM_SPLIT` | `142,998,180 B` (`136.37 MiB`) | `581.9 KiB / scenario` |
| **Phase-1 Assets Lock, Manifests, Ledgers, Views, Cards, Registry** | `40` | Parquet / JSON / YAML / `.npz` / `.pkl` / `.csv` | `3,153,932 B` (`3.01 MiB`) | — |
| **Phase-2 `modal_scada` (`79,261` win, 92 cols, `float32`) + meta** | `23` + `4` | PyArrow Zstd level 1, row group `512` | `574,858,631 B` (`548.23 MiB`) | `7.08 KiB / window` |
| **Phase-2 `modal_clean` (`79,261` win, 92 cols, `float32`) + meta** | `23` + `4` | PyArrow Zstd level 1, row group `512` | `571,402,412 B` (`544.93 MiB`) | `7.04 KiB / window` |
| **Colab Handoff Bundles (`dist_colab/`)** | `5` | Uncompressed `.tar` + PVT `.npz` + manifest + SHA-256 | `1,146,407,515 B` (`1.07 GiB`) | Ready for Drive upload |

### 9.2 Verified `dist_colab/` Handoff Manifest (`sha256sum -c` — 4/4 OK)

| File (`dist_colab/`) | Size (Bytes) | Full SHA-256 Digest | Verification |
|---|---:|---|---|
| `pipetwin_v4_1_prod8k_modal_scada.tar` | `574,883,840` (`548.25 MiB`) | `b0c90e2c04ec53a35d18185e9e421c77743a1ca58dc4b6c0542c67a92bef6e0b` | `OK` |
| `pipetwin_v4_1_prod8k_modal_clean.tar` | `571,432,960` (`544.96 MiB`) | `f3b0331032c410775cd6ab5bc60f51c08c7bc6af9b3f70a8ab3b1d5dcafb596f` | `OK` |
| `gerg2008_pvt_50x50_33ec2b8c.npz` | `74,571` (`72.82 KiB`) | `33ec2b8c848320848e101f9978b90760da964675a2f272fe40a066825d828836` | `OK` |
| `prod8k_handoff_manifest.json` | `15,755` (`15.39 KiB`) | `2988c441faeef2c1694d5163ee67ec46ab98b1977962812c60cb55d277c2739a` | `OK` |
| `sha256sums.txt` | `389` | `be1f6b6303c1e43f561f22c101b716ae7efa6c822f00f06c50471faebdbe0695` | Manifest |

### 9.3 Sealing & EDA Studio Readiness

* **Immutability Seal:** `data/physics_pool_prod/{campaigns,ood_packs,views}` are sealed read-only (`chmod -R a-w`).
* **EDA Studio Launch:** Verified via `eda_studio.io_layer` (`discover_views`, `discover_projections`, `load_projection_artifacts` — `3` sealed views, `2` projections, `12/12` QA gates, `84` norm keys). Launch against the production directories via [`eda_studio/cli.py`](../eda_studio/cli.py):

```bash
./venv/bin/python -m eda_studio.cli \
  --physics-pool-dir data/physics_pool_prod \
  --projections-dir data/projections_prod \
  --default-view pool-v4.1-prod-8k
```

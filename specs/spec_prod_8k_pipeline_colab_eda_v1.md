---
id: SPEC-OPS-8K-V1.0
title: "SPEC-OPS-8K-V1.0: Dyadic 8k Local Production Runner, Kaggle Dataset Handoff & EDA Arena Integration"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "SPEC-OPS-8K-V1.0"
  - "Prod-8k Ops Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "scripts/run_prod_8k_local.sh"
  - "scripts/prod8k_ops.py"
  - "configs/dg_v4_1_prod8k_b0.yaml"
  - "configs/dg_v4_1_prod8k_bnext.yaml"
  - "tests/test_prod_8k_ops_spec.py"
---

# `SPEC-OPS-8K-V1.0`: Dyadic 8k Local Production Runner, Kaggle Dataset Handoff & EDA Arena Integration

**Document ID:** `SPEC-OPS-8K-V1.0` *(Stage 7 handoff updated for [`SPEC-KAGGLE-TRAIN-V1.0`](spec_kaggle_training_v1.md))*  
**Status:** Active / Executed (`pool-v4.1-prod-8k` sealed & audited `12/12` PASS on both projections)  
**Author:** Phd. PE. S. E. ZARITA  
**Implementation:** [`scripts/run_prod_8k_local.sh`](../scripts/run_prod_8k_local.sh), [`scripts/prod8k_ops.py`](../scripts/prod8k_ops.py), [`scripts/push_kaggle_assets.sh`](../scripts/push_kaggle_assets.sh), [`scripts/pull_kaggle_results.sh`](../scripts/pull_kaggle_results.sh), [`configs/dg_v4_1_prod8k_b0.yaml`](../configs/dg_v4_1_prod8k_b0.yaml), [`configs/dg_v4_1_prod8k_bnext.yaml`](../configs/dg_v4_1_prod8k_bnext.yaml), [`configs/prepare_v4_1_1h_168h_clean.yaml`](../configs/prepare_v4_1_1h_168h_clean.yaml)

---

## 1. Objective

`SPEC-OPS-8K-V1.0` specifies the end-to-end operational pipeline for generating an **8,192-scenario (`2^13`) dyadic production Physics Pool** plus **240 OOD scenarios (`3×80`)** on commodity multi-core hardware (e.g., 4 physical cores, 7.2 GiB RAM), compiling dual Phase-2 projections (`modal_scada` and `modal_clean`), auditing both under strict `--production` clean-git lineage, sealing the pool read-only, exporting SHA-256 verified Kaggle GPU dataset handoff bundles (`dist_kaggle/`), and closing the loop with local EDA Studio inspection.

---

## 2. Seven-Stage Local Production Workflow (`scripts/run_prod_8k_local.sh`)

| Stage | Operation | Key Safety / Performance Invariants |
|---|---|---|
| **Stage 1: Pre-Flight Guards** | Verify thread pinning (`OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1`), `>= 10 GiB` free disk space, clean git tree (`git status --porcelain == ""`), and `validate_repo.py --skip-pytest` | Hard-fails immediately on any violation (`--preflight-only` dry check supported) |
| **Stage 2: Dyadic 4-Block Phase-1** | Runs `cmp_202612_prod8k_b0` (`sobol_idx [0, 2048)` + `3×80` OOD) and `b1..b3` (`[2048, 8192)`) with `master_seed=20261204`, `--workers 4`, `nice -n 5`, `systemd-inhibit --what=sleep:idle`, and `15 s` inter-block thermal cooldown | Idempotent resumability via `dataset_card.json` existence check; avoids SMT oversubscription |
| **Stage 3: Cumulative Scaling Views** | Emits declarative JSON views `pool-v4.1-prod-2k.json` (`b0`), `pool-v4.1-prod-4k.json` (`b0..b1`), and `pool-v4.1-prod-8k.json` (`b0..b3` + OOD) | Enables sample-complexity scaling curves (`2k → 4k → 8k`) without duplicating Parquet files |
| **Stage 4: Dual Phase-2 Compilation** | Compiles `proj_1h_lh13_lf168_modal_scada` and `proj_1h_lh13_lf168_modal_clean` from `pool-v4.1-prod-8k` (`0` PDE re-runs, `79,261` windows each) | Bounded backpressure in `prepare_ml.py` (2-part prefetch + `BoundedSemaphore(2)` + Arrow memory pool release) holds peak RSS near `2.25 GiB` |
| **Stage 5: Dual `--production` QA Audits** | Runs full 12-gate `ISO/IEC 5259-2:2024` audit with `--smoke-dataloader --verify-steady-branch-grad --production` on both projections | Hard-stops on non-zero exit; requires `12/12` PASS before sealing or `dist_kaggle/` export |
| **Stage 6: Immutable Sealing** | Applies `chmod -R a-w data/physics_pool_prod/{campaigns,ood_packs,views}` | Prevents accidental post-audit mutation |
| **Stage 7: Kaggle Dataset Handoff Export** | Assembles `dist_kaggle/prod8k_scada/` and `dist_kaggle/prod8k_clean/` (via `prod8k_ops.py export-kaggle-dataset`, configurable via `PIPETWIN_DIST_KAGGLE_DIR`) containing each audited projection tree (`shards/`, `normalization.json`, `modal_basis.npz`, `prepare_card.json`, `qa_report.json`), locked `gerg2008_pvt_50x50_<sha8>.npz`, `prod8k_handoff_manifest.json`, `sha256sums.txt`, and `dataset-metadata.json`, then verifies `sha256sum -c` | Eliminates Drive FUSE streaming and runtime `.tar` extraction by mounting private datasets directly on Kaggle local SSD (`/kaggle/input/`); legacy `emit-handoff-manifest` / `write-sha256sums` subcommands remain available for backward compatibility |

---

## 3. Kaggle Handoff & EDA Studio Integration (§4)

- **Environment Variable Alignment:** `PIPETWIN_POOL_DIR`, `PIPETWIN_PROJ_DIR`, `PIPETWIN_DEFAULT_VIEW` map cleanly alongside `PIPEPOOL_*` in `eda_studio/cli.py`.
- **Dual-Projection Scientific Value:** Comparing `modal_scada` vs. `modal_clean` isolates the irreducible observation/inlet-drift error floor (`-61.4%` to `-72.4%` RMSE drop on `causal_steady_weymouth`, quantifying the headroom available to online MHE).
- **Predictions Return Loop:** `scripts/pull_kaggle_results.sh <slug>` downloads Stage-B Kaggle kernel outputs (`predictions_eval.parquet` covering all `16,176` held-out windows across `val`, `test`, and `3` OOD packs plus `eval_scorecard.json`) directly into `data/projections_prod/eval_runs/<slug>/` for automatic discovery and side-by-side comparison inside EDA Studio View 4 (`eda_studio/pages_impl/baseline_arena.py`). See [`SPEC-KAGGLE-TRAIN-V1.0`](spec_kaggle_training_v1.md).

---

## 4. Verified Production Telemetry & Tests

- Full execution telemetry: [`docs/prod_8k_generation_report.md`](../docs/prod_8k_generation_report.md) (`8,191/8,192` main + `240/240` OOD accepted, `10.48 pipe-yr/min`, `6,512.3 win/s` DataLoader, `12/12` gates PASS on both projections).
- Operational unit tests: `tests/test_prod_8k_ops_spec.py`.

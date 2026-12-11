---
id: SPEC-EDA-V1.0
title: "SPEC-EDA-V1.0: Local Visual EDA, Data QA & Configuration Studio"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "SPEC-EDA-V1.0"
  - "EDA Studio Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "eda_studio/app.py"
  - "eda_studio/cli.py"
  - "eda_studio/io_layer.py"
  - "eda_studio/diagnostics.py"
---

# `SPEC-EDA-V1.0`: Local Visual EDA, Data QA & Configuration Studio

**Document ID:** `SPEC-EDA-V1.0`  
**Status:** Active / Verified  
**Author:** Phd. PE. S. E. ZARITA  
**Package:** [`eda_studio/`](../eda_studio/) · **CLI:** `pipepool-studio` / `python -m eda_studio.cli`

---

## 1. Objective & Architectural Constraints

`SPEC-EDA-V1.0` defines a local-first, read-only visual inspection and QA sign-off workbench for **PipeTwin-450** v4.1 Physics Pools (`data/physics_pool*/`) and Phase-2 ML Projections (`data/projections*/`).

### Hard Non-Functional Requirements
1. **Zero Full-Pool RAM Loads:** Must open a `5+ GiB` Prod-8k Physics Pool (`8,431` trajectories, `8.1M` rows) in `< 1 s` by scanning only `manifest.parquet` metadata and loading individual 240 h trajectories via PyArrow row-group random access (`row_group_idx`) and column projection (`eda_studio/io_layer.py`).
2. **Strict Read-Only Discipline:** Zero writes to sealed Physics Pool or Projection directories; safe against `chmod -R a-w` immutable datasets.
3. **Pure PyArrow + Plotly + Streamlit:** Zero `fastparquet` dependency; all interactive plots render via Plotly (`eda_studio/plots.py`) with Okabe-Ito scientific palettes and neutral `Inlet` / `Outlet` station terminology.
4. **Safe Subprocess Execution (`shell=False`):** CLI (`eda_studio/cli.py`) and optional runner bridge (`eda_studio/runner_bridge.py`) construct explicit argument lists with `shell=False` and validate port bounds (`1..65535`).
5. **Bounded Cache Governance:** All `@st.cache_data` loaders key on directory/file mtime signatures (`_dir_sig_for_views`, `view_manifest_mtime_sig`, `projection_artifacts_mtime_sig`) with one-click cache reset.

---

## 2. CLI & Environment Contract (§5)

Entry point `pipepool-studio` (installed via `pyproject.toml`) or `python -m eda_studio.cli` accepts:
- `--physics-pool-dir` (env precedence: `PIPEPOOL_PHYSICS_POOL_DIR` > `PIPETWIN_POOL_DIR` > `data/physics_pool`)
- `--projections-dir` (env precedence: `PIPEPOOL_PROJECTIONS_DIR` > `PIPETWIN_PROJ_DIR` > `data/projections`)
- `--configs-dir` (env: `PIPEPOOL_CONFIGS_DIR` > `configs`)
- `--default-view` (env: `PIPEPOOL_DEFAULT_VIEW` > `PIPETWIN_DEFAULT_VIEW`)
- `--port` (default `8501`), `--headless`, `--version`

---

## 3. Core Views & Functional Components

| Module | Responsibilities |
|---|---|
| `eda_studio/app.py` | Full-width top control bar (View, Split, Event Family, Active Scenario selector, Extreme-Case quick-jump menu, Refresh Cache button) + 4-tab layout |
| `eda_studio/pages_impl/view_mass_conservation.py` | View 1: Barotropic closure ($\varepsilon_{\text{baro}}$) vs. Saharan thermal breathing ($\varepsilon_{\text{breath}}$) scatter/distribution diagnostics with cross-view click-to-inspect selection |
| `eda_studio/pages_impl/signoff_panels.py` | Production QA Sign-Off (`render_qa_and_lineage_panel`) showing 12/12 `ISO/IEC 5259-2:2024` gates & `assets_lock/` SHA-256 verification + Gate A.1 5×5 quintile heatmap & rejection ledger (`render_gate_a1_and_rejections_expander`) |
| `eda_studio/pages_impl/view_sampling_distributions.py` | View 2: 7-D hypercube $\Omega$ marginal histograms, 2-D scatter projections, and Gate B.3 ODD `[q05, q95]` containment verification |
| `eda_studio/pages_impl/view_trajectory.py` | View 3: On-demand 240 h single-scenario time series (Inlet/Outlet $P, \dot{m}, T$, linepack), axial spatial profile snapshots (`nodes 0..39`), and space-time Hovmöller heatmaps |
| `eda_studio/pages_impl/view_forecast_windows.py` | View 4: Causal `[-12 h, +168 h]` window inspector (`X_hist`, `U_fut`, `P_ends_fut`), 38-mode DST-I reconstruction audit, and A/B projection diff (`modal_scada` vs. `modal_clean`) |
| `eda_studio/pages_impl/baseline_arena.py` | Colab GPU `predictions_eval.parquet` overlay (`render_baseline_arena_expander`) comparing trained surrogates against Gate C.4 causal baselines across `val`, `test`, and 3 OOD packs |
| `eda_studio/config_schema.py` | Pydantic validation schemas for v4.1 Phase-1 and Phase-2 YAML configs (`enable_outlet_T_deadband`, `outlet_T_deadband_K`, hypercube bounds, QA thresholds) |
| `eda_studio/diagnostics.py` | Pure-Python/NumPy KPI aggregators, extreme-case preset selection, and outlet trip threshold (`40 barg` / `41.01325 bar abs`) diagnostics |

---

## 4. Verification & Acceptance Tests

- Automated suite: `tests/eda_studio/` verifying CLI parsing, `io_layer` row-group projection, diagnostics, Plotly builders, Pydantic schema validation, sign-off panels, baseline arena, and headless Streamlit rendering.
- Companion user guide: [`docs/eda_studio_guide.md`](../docs/eda_studio_guide.md).

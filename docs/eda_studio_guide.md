---
id: GUIDE-EDA-STUDIO
title: "Visual EDA, QA Sign-Off & Baseline Arena Studio Guide (SPEC-EDA-V1.0)"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "EDA Studio Guide"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "eda_studio/app.py"
  - "eda_studio/cli.py"
  - "eda_studio/io_layer.py"
  - "eda_studio/pages_impl/baseline_arena.py"
---

# Visual EDA, QA Sign-Off & Baseline Arena Studio Guide (`SPEC-EDA-V1.0`)

**Author:** Phd. PE. S. E. ZARITA  
**Package:** [`eda_studio/`](../eda_studio/) · **CLI:** `pipepool-studio` / `python -m eda_studio.cli`

---

## 1. Purpose & Design Principles

The **PipeTwin-450 Visual EDA & QA Studio** is a local-first Streamlit + Plotly workbench designed for inspecting multi-gigabyte Phase-1 Physics Pools and Phase-2 ML Projections without loading full trajectory tables into RAM:

- **Zero-Copy Columnar Projection (`eda_studio/io_layer.py`):** Uses PyArrow column pruning and row-group indexing (`row_group_idx` in `manifest.parquet`) to fetch a single 240 h trajectory in `< 15 ms` even inside a 5 GiB sealed Prod-8k pool.
- **Read-Only Safety:** Never mutates sealed `data/physics_pool*/` or `data/projections*/` directories.
- **Bounded Caching:** All `@st.cache_data` loaders key on directory/file mtime signatures with explicit **Refresh cache** invalidation.
- **Plain-English QA Sign-Off & Kaggle / Surrogate Baseline Arena:** Displays the 12/12 `ISO/IEC 5259-2:2024` gates, Gate A.1 5×5 quintile matrix, rejection ledger, and overlays Kaggle/local GPU `eval_runs/<slug>/predictions_eval.parquet` or multi-architecture `master_predictions.parquet` exports (including `M6_iukf` calibrated overlays) directly onto Gate C.4 causal baselines.

---

## 2. Installation & Launch

```bash
# Install optional studio extras into the repository virtual environment
./venv/bin/python -m pip install --no-deps -e .
./venv/bin/python -m pip install streamlit pydantic psutil

# Launch against Pilot-128
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool \
    --projections-dir data/projections \
    --default-view pool-v4.1-pilot \
    --port 8501

# Launch against sealed Prod-8k
./venv/bin/python -m eda_studio.cli \
    --physics-pool-dir data/physics_pool_prod \
    --projections-dir data/projections_prod \
    --default-view pool-v4.1-prod-8k
```

### Environment Variables & Precedence

CLI flags take highest precedence, followed by primary `PIPEPOOL_*` variables, then concise `PIPETWIN_*` aliases:

| CLI Flag | Primary Env Var | Concise Alias | Default |
|---|---|---|---|
| `--physics-pool-dir` | `PIPEPOOL_PHYSICS_POOL_DIR` | `PIPETWIN_POOL_DIR` | `data/physics_pool` |
| `--projections-dir` | `PIPEPOOL_PROJECTIONS_DIR` | `PIPETWIN_PROJ_DIR` | `data/projections` |
| `--configs-dir` | `PIPEPOOL_CONFIGS_DIR` | — | `configs` |
| `--default-view` | `PIPEPOOL_DEFAULT_VIEW` | `PIPETWIN_DEFAULT_VIEW` | First discovered view |
| `--port` | — | — | `8501` |
| `--headless` | — | — | `false` |

---

## 3. Interactive Views & Workflows

### Top Control Bar (`eda_studio/app.py`)
- **Dataset View Selector:** Discovers all declarative JSON views (`pool-v4.1-pilot`, `pool-v4.1-prod-2k`, `4k`, `8k`).
- **Split & Event-Family Filters:** Slice across `all`, `in_distribution`, `train`, `val`, `test`, or individual OOD packs, and across any of the 6 disturbance families.
- **Extreme-Case Quick Jump:** One-click jump to **Worst barotropic error**, **Max thermal breathing**, or **Lowest outlet pressure** directly from the active manifest.

### View 1 — Mass Conservation & QA Sign-Off (`view_mass_conservation.py`, `signoff_panels.py`)
- Interactive scatter & violin diagnostics of $\varepsilon_{\text{baro}}$ (barotropic continuity closure) vs. $\varepsilon_{\text{breath}}$ (Saharan diurnal thermal breathing) against hard-fail thresholds (`0.05%` and `2.50%`).
- Clicking any scatter point loads that exact scenario into View 3.
- **Production QA & Lineage Sign-Off Panel:** Full 12/12 `ISO/IEC 5259-2:2024` traffic-light table, SHA-256 `assets_lock/` verification badges, Gate A.1 `5×5` $(\alpha_\varepsilon \times P_{\text{anchor}})$ quintile acceptance heatmap, and rejection ledger inspector.

### View 2 — Sampling Distributions (`view_sampling_distributions.py`)
- Marginal histograms and 2-D scatter projections over the 7-D scrambled Sobol hypercube $\Omega$ (`alpha_eps`, `k_c`, `lhs_eps_drift_prior_kg_s`, `p_anchor_bar`, `m_ss_kg_s`, `dT_season_K`, `alpha_T_diurnal`).
- Verifies Gate B.3 ODD interior containment (`[q05, q95]`) and OOD pack exterior coverage visually.

### View 3 — 240 h Trajectory & Space-Time Inspector (`view_trajectory.py`)
- Loads any single scenario on demand from its exact Parquet row group.
- Displays synchronized Inlet/Outlet pressure, flow, temperature, and linepack time series (`0–240 h`), axial spatial snapshots along the `450.085 km` trunkline (`nodes 0..39`), and space-time Hovmöller pressure/flow heatmaps.

### View 4 — Forecast Windows & Surrogate Baseline Arena (`view_forecast_windows.py`, `baseline_arena.py`)
- Inspects causal `[-12 h, +168 h]` Phase-2 forecast windows (`X_hist`, `U_fut`, `P_ends_fut`), 38-mode DST-I reconstruction residuals, and **A/B projection diffs** (`modal_scada` vs. `modal_clean` Virtual SCADA noise, outlet temperature deadband, and inlet meter drift offset).
- **Kaggle / Surrogate Baseline Arena (`baseline_arena.py`):** Auto-discovers `eval_runs/<slug>/predictions_eval.parquet` bundles pulled via `scripts/pull_kaggle_results.sh`, multi-architecture `master_predictions.parquet` exports, or manually uploaded `.parquet`/`.npz` prediction bundles (with sibling `eval_scorecard.json` summaries and `M6_iukf` calibrated parameter overlays $\hat{\alpha}_\varepsilon, \hat{k}_c, \hat{\varepsilon}_{\text{drift}}$) to compare neural surrogates (`PI-GRU`, `PI-LSTM`, `FNO-FiLM`, `PipelineTransformer`) side-by-side against Gate C.4 `persistence`, `damped_linear_extrap`, and `causal_steady_weymouth` across all 5 evaluation splits and window classes (`steady_state`, `mild_transient`, `heavy_transient`).

---

## 4. Automated Verification

The EDA Studio test suite (`tests/eda_studio/`) verifies columnar I/O, diagnostics, Plotly figure generation, Pydantic config validation (`config_schema.py`), `shell=False` CLI construction, and headless Streamlit app smoke rendering:

```bash
MPLBACKEND=Agg ./venv/bin/python -m pytest tests/eda_studio/ -v
```

For full specification details, see [`specs/spec_eda_qa_studio_v1.md`](../specs/spec_eda_qa_studio_v1.md).

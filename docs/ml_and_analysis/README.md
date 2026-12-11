---
id: REF-ML-ANALYSIS-INDEX
title: "ML Preparation & Dataset Analysis — Reference Index"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "ML & Analysis Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/ml_prep/ml_prep.py"
  - "data_generation/analysis/qa_analysis.py"
---

# ML Preparation & Dataset Analysis — Reference Index

Verified against code on 2026-11-30. Paths are relative to repo root; `file:line` citations in each module doc are authoritative over archived hints in `docs_legacy/`.

---

## 1. Module Map

| Document | Source Module | Lines | Responsibility |
|---|---|---|---|
| [ml_prep.md](ml_prep.md) | [data_generation/ml_prep/ml_prep.py](../../data_generation/ml_prep/ml_prep.py) | 488 | Phase 2 orchestrator (`run_prepare_ml`): stratified scenario splitting, symlink organization, sensor drift overlay, `net_boundary_flow_kg_s`, train-only `normalization.json`, multiprocessing window extraction, `ml_manifest.parquet`. |
| [windows.md](windows.md) | [data_generation/ml_prep/windows.py](../../data_generation/ml_prep/windows.py) | 370 | `MLWindow`, causal `merge_asof` uniform resampling, $[-H,0]$ / $(0,F]$ windowing, $P_0$ anchor + $\Delta P$ target grounding, interior spatial sensor masking, transient class labeling & steady-state subsampling, 3-partition Parquet layout. |
| [derived_labels.md](derived_labels.md) | [data_generation/ml_prep/derived_labels.py](../../data_generation/ml_prep/derived_labels.py) | 56 | Scenario-level scalar event timestamps: `critical_pressure_time_s` ($P_{\text{out}} < 40\text{ barg}$) and `linepack_recovery_time_s` ($M(t)$ drop & recovery across $0.95\,M_{\text{nom}}$). |
| [coverage.md](coverage.md) | [data_generation/ml_prep/coverage.py](../../data_generation/ml_prep/coverage.py) | 56 | `compute_coverage_report` / `save_coverage_report` $\to$ `<dataset>/metadata/coverage.json` (`python -m data_generation coverage`). |
| [qa_analysis.md](qa_analysis.md) | [data_generation/analysis/qa_analysis.py](../../data_generation/analysis/qa_analysis.py) | 754 | Automated P0/P1/P2 quality-assurance suite (`check_*`, `analyze_*`, persistence baseline) $\to$ `<dataset>/qa/qa_report.json`. |
| [generate_report.md](generate_report.md) | [data_generation/analysis/generate_report.py](../../data_generation/analysis/generate_report.py) | 568 | Dark-theme Matplotlib/Seaborn trajectory & histogram plot generator + text summary. |
| [dashboard.md](dashboard.md) | [data_generation/analysis/dashboard.py](../../data_generation/analysis/dashboard.py) | 992 | Interactive Streamlit + DuckDB + Plotly explorer across raw simulations, QA rejections, ML windows, and generation configs. |
| [showcase.md](showcase.md) | [data_generation/analysis/showcase.py](../../data_generation/analysis/showcase.py) | 87 | Synthesizes and plots 1 scenario for each of the 8 transient event families under `data_generation/event_showcase/<family>/`. |
| [extract_stats.md](extract_stats.md) | `extract_stats.py` | 52 | Ad-hoc repo-root summary script targeting `dataset_output_ml/` (contains filename-parsing and row-vs-window counting bugs; see doc). |

*(Note: `data_generation/ml_prep/__init__.py` and `data_generation/analysis/__init__.py` are empty 0-byte package markers.)*

---

## 2. Phase 1 $\to$ Phase 2 $\to$ Analysis Data Flow

```mermaid
flowchart LR
    P1["Phase 1 Output<br/>manifest.parquet + trajectories/*.parquet"] --> MP["ml_prep.run_prepare_ml<br/>(ml_prep.yaml)"]
    MP --> SPLIT["{train,validation,test}/trajectories/*.parquet<br/>(symlinks)"]
    MP --> NORM["metadata/normalization.json<br/>(train-only raw stats)"]
    MP --> WIN["{train,validation,test}/windows/*_windows.parquet<br/>(history | future_prescribed_inputs | future_responses)"]
    MP --> MLM["ml_manifest.parquet<br/>(+ split, critical_pressure_time_s, linepack_recovery_time_s)"]
    P1 --> REP["analysis/generate_report.py"]
    P1 --> DASH["analysis/dashboard.py"]
    WIN --> DASH
    MLM --> DASH
    WIN --> QA["analysis/qa_analysis.py"]
    NORM --> QA
```

---

## 3. CLI Quick Reference

All commands must be invoked from the **repository root**:

```bash
# Phase 2 ML dataset preparation (note: requires fastparquet installed or engine="fastparquet" removed; see ml_prep.md §6)
./venv/bin/python -m data_generation prepare-ml \
  --dataset <raw_dataset_dir> \
  --config data_generation/configs/ml_prep.yaml \
  [--output <ml_ready_dir>] [--seed 42]

# Dataset coverage JSON (see coverage.md §4 for split/manifest path caveats)
./venv/bin/python -m data_generation coverage --dataset <dataset_dir>

# Comprehensive QA suite (writes <dir>/qa/qa_report.json unless --output given)
./venv/bin/python -m data_generation.analysis.qa_analysis --dataset <dir> [--max-load N] [--output <qa_dir>]

# Static PNG plots + summary report
./venv/bin/python -m data_generation.analysis.generate_report --dir <dataset_dir>

# 8-family single-scenario visual showcase (purges data_generation/event_showcase/ first)
./venv/bin/python -m data_generation.analysis.showcase

# Interactive Streamlit explorer (requires streamlit & duckdb installed)
./venv/bin/streamlit run data_generation/analysis/dashboard.py

# Unit tests covering windowing & data generation
./venv/bin/python -m pytest data_generation/tests -q
```

---

## 4. High-Priority Cross-Module Gotchas

1. **`fastparquet` vs `pyarrow` mismatch ([ml_prep.md §6](ml_prep.md#6-edge-cases--known-bugs)):** `ml_prep.py` (`:103, 235, 349, 449`) and `manifest.py` (`:48`) pass `engine="fastparquet"` to `pd.read_parquet`, whereas `requirements.txt` and `./venv` only install `pyarrow==25.0.1`.
2. **Stale sample datasets on disk ([windows.md §7](windows.md#7-edge-cases--known-bugs)):**
   - `test_dataset_5/ml_ready/` matches current boundary-only code (`22` window columns, `delta_*`, `p0_*`, `cond_*`).
   - `test_dataset_full_state/ml_ready/` predates interior `F_seg_*` stripping (`181` cols on disk vs `91` cols if regenerated today).
   - `data/full_dataset_run_50/` predates $\Delta P$ grounding and `inlet_`/`outlet_` column naming (`inlet_*`/`outlet_*`).
   - `test_dataset/ml_ready/` contains 0 windows because all 3 scenarios in `test_dataset/manifest.parquet` were `REJECTED`.
3. **Targets are $\Delta P$, but `normalization.json` stores absolute $P$ stats ([ml_prep.md §3.6](ml_prep.md#36-compute_and_save_normalization-ml_preppy217-269)):** Reconstruct physical pressure via $P(t_0 + \tau) = \texttt{p0\_<col>} + \texttt{delta\_<col>}(\tau)$, and compute $\Delta P$ target standardization over training windows directly.
4. **`coverage` CLI vs split ledger mismatch ([coverage.md §4](coverage.md#4-known-bugs--structural-mismatches)):** `coverage.py` queries `accepted["split"]` on `manifest.parquet`, which lacks `split` (stored in `ml_manifest.parquet`).

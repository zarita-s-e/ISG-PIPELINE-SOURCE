---
id: MOC-PIPETWIN-450
title: "PipeTwin-450 Master Vault Hub"
type: moc
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/moc
aliases:
  - "PipeTwin-450 Hub"
  - "Master MOC"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "README.md"
  - "AGENTS.md"
  - "kaggle/lib/pipetwin_train/__init__.py"
---

# PipeTwin-450 Master Vault Hub

**Author & Maintainer:** Phd. PE. S. E. ZARITA  
**System:** PipeTwin-450 (`450.085 km`, `48-inch` Algerian Sahara Natural Gas Transmission Trunkline)  
**Active Releases:** Platform `v4.1.0` · Surrogate & MHE Library `pipetwin_train v2.4.0`

> [!NOTE] Obsidian Vault Linking Convention
> This repository configures [`.obsidian/app.json`](../.obsidian/app.json) with `"useMarkdownLinks": true` and `"newLinkFormat": "relative"`. Every internal reference inside Markdown body text uses standard relative Markdown links (`[Display Text](relative/path)`) rather than Obsidian double-bracket wikilinks, keeping the vault 100% navigable in Obsidian, GitHub, and automated Gate R-3 link verification ([`scripts/verify_release.py`](../scripts/verify_release.py)).

---

## 1. Core Maps of Content (MOCs) & Orientation

| Hub / Guide | Scope | Audience |
|---|---|---|
| [Theory & Methodology Hub](01_MOC_Theory_and_Methodology.md) | 1-D half-cell FVM PDEs, GERG-2008 `TorchPVTTable`, 38-mode DST-I basis, 5-term loss (`relative_m0` + causal `L_grad`), Analytical Barotropic Mass-Balance Skip, `M6_iukf`, Dual-Timescale AR(1)-CUSUM + 24h EWMA, and CRLB propagation. | Researchers, Physics & MHE Engineers |
| [Verified Code-to-Doc Index](02_MOC_Codebase_Index.md) | AST-verified inventory and relative links to every module in `kaggle/lib/pipetwin_train/` (including `calibration_bench/`), `kaggle/kernels/`, `scripts/`, `tests/kaggle/`, `engine/`, `data_generation/`, and `eda_studio/`. | Developers & Coding Agents |
| [Documentation Index](INDEX.md) | Complete module-by-module directory covering `docs/engine/`, `docs/data_generation/`, `docs/ml_and_analysis/`, `docs/benchmarks/`, `docs/repository/`, and `docs/testing/`. | All Contributors |
| [Project Landing Page](../README.md) | Public summary, quantitative scorecard, repository layout, and copy-pasteable quickstarts. | New Users & Reviewers |
| [Coding Agent Orientation](../AGENTS.md) | Repository invariants (`26,777.2 t ± 0.5 t` linepack, `policy="inlet"`), unit boundaries, and validation commands. | Autonomous Coding Agents |

---

## 2. Active Engineering Specifications (`specs/`)

Full catalog & status matrix: [Engineering Specifications Index](../specs/README.md).

| Spec ID | Title / Scope | Governing Report |
|---|---|---|
| `SPEC-PIPETWIN-V2.3-FINAL` | [`spec_pipetwin_v2_3_final.md`](../specs/spec_pipetwin_v2_3_final.md) — `pipetwin_train v2.4.0` Barotropic Mass-Balance Skip, `M6_iukf`, Dual-Timescale CUSUM + EWMA, and 4-architecture benchmark suite | [Progression Report (`v1.0–v2.3`)](pipetwin_v4_1_progression_report.md) |
| `SPEC-SURROGATE-CALIB-V2.2` | [`spec_surrogate_calib_remediation_v2_2.md`](../specs/spec_surrogate_calib_remediation_v2_2.md) — Boundary de-biasing, `X_hist` flow dropout, future-calm `L_grad` mask, `M6_huber`, AR(1)-CUSUM | [Remediation `v2.2` Report](surrogate_calib_remediation_v2_2_report.md) |
| `SPEC-CAL-BENCH-V1.0` | [`spec_calibration_bench_v1.md`](../specs/spec_calibration_bench_v1.md) — Phase A forensic error attribution (`D-1`..`D-5`), Phase B calibration arena, Phase C gate | [Calibration Bench `v1.0` Report](calibration_bench_v1_report.md) |
| `SPEC-KAGGLE-TRAIN-V1.0` | [`spec_kaggle_training_v1.md`](../specs/spec_kaggle_training_v1.md) — Modular Kaggle `GPU T4 x2` training, parallel Optuna HPO, Dual-T4 DDP, Online MHE & CUSUM | [Kaggle Training Guide](kaggle_training_guide.md) |
| `SPEC-OPS-8K-V1.0` | [`spec_prod_8k_pipeline_colab_eda_v1.md`](../specs/spec_prod_8k_pipeline_colab_eda_v1.md) — 7-stage dyadic `8,192`-scenario runner, dual projections, sealing & `dist_kaggle/` export | [Prod-8k Generation Report](prod_8k_generation_report.md) |
| `SPEC-EDA-V1.0` | [`spec_eda_qa_studio_v1.md`](../specs/spec_eda_qa_studio_v1.md) — Local Streamlit + Plotly Visual EDA, QA Sign-Off & Baseline Arena (`pipepool-studio`) | [EDA Studio Guide](eda_studio_guide.md) |
| `SPEC-DG-V4.1` | [`spec_data_generation_v4_1.md`](../specs/spec_data_generation_v4_1.md) — Phase-1 Sobol Physics Pool + OOD packs, Phase-2 38-mode DST-I projections, 12-gate ISO 5259-2 audit | [Data Generation Guide](data_generation_guide.md) |
| `SPEC-REL-V4.1` | [`spec_release_cleanup_anonymization_v1.md`](../specs/spec_release_cleanup_anonymization_v1.md) — Zero-leak anonymization, artifact size limits, and automated R-1..R-4 gates | [Benchmarks & Assurance](benchmarks_and_assurance.md) |

---

## 3. Architecture, Progression Reports (`v1.0`–`v2.3`) & Guides

### Architecture & Methodology
- [PipeTwin-450 v2.4.0 Consolidated Architecture & Methodology](architecture_and_methodology.md) — Unified reference covering Encoder-Decoder + FiLM + DST-I + `TorchPVTTable` + Boundary De-Biasing + Analytical Barotropic Mass-Balance Skip + `M6_iukf` + Dual-Timescale AR(1)-CUSUM + 24h EWMA.
- [System Architecture & Engine Physics Formulation](architecture.md) — Core 1-D PDE solver, half-cell stencil, CoolProp GERG-2008 bilinear lookup, and Saharan Two-Scale thermal closure.
- [Data Generation Guide](data_generation_guide.md) · [Visual EDA Studio Guide](eda_studio_guide.md) · [Kaggle Training Guide](kaggle_training_guide.md).

### Benchmark & Progression Reports (`v1.0` → `v2.3`)
- **[Progression Report (`v1.0 → v2.1 → v2.2 → v2.3`)](pipetwin_v4_1_progression_report.md)** — Completed `v2.3` 240-scenario Kaggle evaluation (`test` settled oracle `0.0233 bar`, `test` overall `0.0326 bar`, `D-2` `passed = True` with $\eta_{\text{drift}} = 0.994$, `M6_iukf` `12.9 ms` on T4, `test_cal_80` `RMSEs = 0.0780 bar`, `FAR/30d = 0.19`, and physical CRLB propagation).
- **[Remediation `v2.2` Report](surrogate_calib_remediation_v2_2_report.md)** — Elimination of `PATH_2` (`steady_state` RMSE `0.2793 → 0.0288 bar`) and discovery of the `~24 h` GRU leaky-integrator saturation ceiling.
- **[Calibration Bench `v1.0` Report](calibration_bench_v1_report.md)** — Zero-retraining forensic root-cause decomposition on frozen `PI-GRU v2.1` (`D-1`..`D-5` & `M0`–`M7`).
- **[Consolidated Assurance Scorecard](benchmarks_and_assurance.md)** — 5-gate Engine V&V + 12-gate `ISO/IEC 5259-2:2024` / `DNV-RP-A204 / 0497 / 0513 / 0665` benchmarks.
- **[Pilot-128 Benchmarks & Logs](dg_v4_1_benchmarks_and_logs.md)** · **[Prod-8k Generation Report](prod_8k_generation_report.md)**.

---

## 4. Literature Review & LaTeX Manuscript Hub

- **[Thematic Literature Review & SOTA Positioning](literature_review_and_positioning.md)** — Pillars I–V synthesis, Research Gap Matrix (`G1`–`G6`), and quantitative SOTA comparison.
- **[Verified BibTeX Database (`references.bib`, 49 Entries)](references.bib)** — Clean `elsarticle`-compatible bibliography.
- **[Standalone Progression Manuscript (`pipetwin_v4_1_progression_report.tex`)](pipetwin_v4_1_progression_report.tex)** — Publication-grade LaTeX report synced with `v2.3` results.
- **[Master Research Monograph (`main.pdf`)](latex/main.pdf)** ([`main.tex`](latex/main.tex)) — Full 17-chapter + 3-appendix LaTeX monograph (including `ch17_surrogate_modelling.tex` and `ch18_online_calibration_fdi_benchmarks.tex`).
- **[Pilot-128 LaTeX Report](latex/dg_v4_1_benchmarks_report/dg_v4_1_benchmarks_report.pdf)** · **[Engine v4.0 V&V Audit Report](latex/v4_vv_audit_report/v4_vv_audit_report.pdf)**.

---

## 5. Repository Archive & Superseded Artifacts

- **[Archive & Provenance Manifest](../archive/README.md)** — Complete provenance ledger for superseded specs ([`spec_colab_training_hpo_v1.md`](../archive/specs_superseded/spec_colab_training_hpo_v1.md)), legacy guides & logs ([`colab_training_guide.md`](../archive/reports_legacy/colab_training_guide.md), [`calibration_bench_v1_implementation_logs.txt`](../archive/reports_legacy/calibration_bench_v1_implementation_logs.txt)), legacy Colab HPO notebook ([`colab_gpu_train_hpo_v4_1.ipynb`](../archive/legacy_notebooks/colab_gpu_train_hpo_v4_1.ipynb)), and legacy v3.x scripts.

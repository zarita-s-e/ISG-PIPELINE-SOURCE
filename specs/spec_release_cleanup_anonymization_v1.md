---
id: SPEC-REL-V4.1
title: "SPEC-REL-V4.1: Public Open-Source Release Cleanup, Anonymization & Verification Gates"
type: spec
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/spec
  - pipetwin/architecture
aliases:
  - "SPEC-REL-V4.1"
  - "Release Cleanup & Anonymization Spec"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "scripts/verify_release.py"
  - "tests/test_release_gates.py"
  - "validate_repo.py"
---

# `SPEC-REL-V4.1`: Public Open-Source Release Cleanup, Anonymization & Verification Gates

**Document ID:** `SPEC-REL-V4.1`  
**Status:** Active (Enforced by `scripts/verify_release.py` and `tests/test_release_gates.py`)  
**Author:** Phd. PE. S. E. ZARITA

---

## 1. Objective & Release Scope

`SPEC-REL-V4.1` establishes the anonymization, repository hygiene, archival, documentation, and automated verification standards required to publish **PipeTwin-450 (`v4.1.0`)** as a clean, reproducible open-source MIT-licensed repository while maintaining bit-exact physical fidelity and full V&V reproducibility.

---

## 2. Mandatory Lexicon & Attribution Rules

### 2.1 Preserved Domain & Author Context
1. **Algerian Sahara Geographical & Thermal Context:** References to `Sahara`, `Saharan`, `Algeria`, and `Algerian` are explicitly **preserved** to retain accurate physical, climatic, and elevation-corridor context (`450.085 km`, `462 m → 751 m`).
2. **Author Attribution:** **`Phd. PE. S. E. ZARITA`** is the canonical author across `LICENSE` (`Copyright (c) 2026 Phd. PE. S. E. ZARITA`), `pyproject.toml`, `README.md` (including BibTeX citation), `CHANGELOG.md`, `AGENTS.md`, `docs/`, `specs/`, and LaTeX title/metadata fields.
3. **Anonymized Field SCADA & Elevation Benchmarks:**
   - Raw field measurements are preserved numerically (zero synthetic alteration) in [`data/scada_transient_317h.csv`](../data/scada_transient_317h.csv) with all calendar dates (`YYYY-MM-DD`) replaced by neutral elapsed hours `TIME_H` (`0.0, 1.0, ..., 370.0`), LF line endings, and exact clean header:
     `TIME_H,INLET Q,INLET P,INLET T,OUTLET Q,OUTLET P,OUTLET T`
   - Elevation profile is preserved byte-identically as [`data/elevation_profile.csv`](../data/elevation_profile.csv) (`,x,z` header, 13 block-valve waypoints).

### 2.2 Canonical Replacements & Zero-Leak Denylist
All proprietary station names, field/operator identifiers, enterprise logos, legacy workspace folder names, and workstation home paths (Unix or Windows user directories) are eliminated across tracked filenames, source code, configs, notebooks, JSON reports, Markdown docs, LaTeX `.tex`/`.bib`/`.pdf` files, PNG/PDF figures, and binary `.npz`/`.pkl` metadata:

| Concept | Canonical Public Identifier |
|---|---|
| Project / Package | `PipeTwin-450` / `pipetwin-450` / `PIPETWIN_*` |
| Upstream Station ($x = 0\text{ m}$) | `Inlet` / `Inlet Station` / `inlet` |
| Downstream Station ($x = 450{,}085\text{ m}$) | `Outlet` / `Outlet Station` / `outlet` |
| Trunkline Corridor | `Inlet–Outlet` / `450 km Algerian Sahara trunkline` |
| Trip Pressure Key | `outlet_trip_pressure_barg` (`OperatingConditions.outlet_trip_pressure`) |
| Outlet Temp Deadband Keys | `enable_outlet_T_deadband`, `outlet_T_deadband_K` |
| Two-Scale Thermal Constructor | `TwoScaleThermalParams.default_trunkline()` (`.inlet_harm`, `.outlet_harm`) |
| Colab Handoff Tarballs | `pipetwin_v4_1_prod8k_modal_scada.tar`, `pipetwin_v4_1_prod8k_modal_clean.tar` |

---

## 3. Repository Hygiene & Archival Rules

- **Root Publishable Suite:** `README.md`, `AGENTS.md`, `CHANGELOG.md`, `LICENSE` (MIT), `pyproject.toml`, `requirements.txt` (pure PyArrow; zero `fastparquet`).
- **Curated Documentation & Specs:** Five publishable guides under `docs/` (`architecture.md`, `data_generation_guide.md`, `benchmarks_and_assurance.md`, `eda_studio_guide.md`, `colab_training_guide.md`), high-DPI anonymized plots in `docs/figures/`, sanitized module references and recompiled `< 5 MiB` LaTeX PDFs in `docs/latex/`, and five active v4.1 specs in `specs/`.
- **Legacy Archival:** Superseded v3.x root scripts, legacy Colab/Kaggle notebooks, and pre-refactor prototypes live under `archive/legacy_scripts/` (sanitized and inventoried in `archive/README.md`).
- **Untracked / Gitignored Artifacts:** Enterprise logos, large Plotly HTML exports (`lookup_tables/*.html`), raw pre-anonymization CSVs, local Physics Pools (`data/physics_pool*/`), Projections (`data/projections*/`), Colab bundles (`dist_colab/`), caches, and LaTeX build intermediates.

---

## 4. Automated Release Verification Gates (`scripts/verify_release.py`)

`./venv/bin/python scripts/verify_release.py --strict` enforces four mandatory release gates (exiting `2` on Gate R-1 leak failure, non-zero on any other failure, and `0` only on full pass):

| Gate | Name | Enforcement Criteria |
|---|---|---|
| **Gate R-1** | Zero-Leak Anonymization Scanner | Scans all `git ls-files` tracked paths, text contents (`.py`, `.md`, `.yaml`, `.yml`, `.json`, `.tex`, `.bib`, `.ipynb`, `.sh`, `.csv`, `.toml`, `.ini`, `.txt`, `.cfg`), and `.npz`/`.pkl` metadata against the forbidden regex suite while explicitly permitting `Algerian Sahara` and `Phd. PE. S. E. ZARITA` (and rejecting `/home/<user>` workstation paths) |
| **Gate R-2** | Functional & Numerical Regression | Runs headless `pytest` across all active test suites, executes `validate_repo.py --skip-pytest`, and verifies numerical invariance: nominal half-cell steady linepack = `26,777.2 t ± 0.5 t` and locked `policy="inlet"` calibration logic |
| **Gate R-3** | Repository Hygiene, Links & Size | Zero tracked files `> 5 MiB` (`5,242,880` bytes); clean working tree under `--strict`; all tracked `.ipynb` pass `nbformat.validate()` + `ast.parse()` with zero leaked output paths; 100% of relative Markdown links across `README.md`, `AGENTS.md`, `docs/**/*.md`, `specs/**/*.md`, and `archive/README.md` resolve to existing tracked files; `data/scada_transient_317h.csv` (zero `YYYY-MM-DD`) and `data/elevation_profile.csv` tracked |
| **Gate R-4** | Git History Audit (`--check-git-history`) | Verifies squashed single-commit public history (`git rev-list --count HEAD == 1`) or zero Gate R-1 matches across commit messages and diffs on the public release branch |

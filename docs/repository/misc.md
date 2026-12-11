---
id: REF-REPO-MISC-ARCHIVE-NOTE
title: "Historical Archive & Retired misc/ Scaffolding (v4.1 Note)"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/superseded
aliases:
  - "Retired Misc Scaffolding Note"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "archive/README.md"
  - "scripts/verify_release.py"
---

# Historical Archive & Retired `misc/` Scaffolding (`v4.1` Note)

During early development (`v3.x`), the repository contained a `misc/` directory holding pre-refactor monolithic Python files, one-off AST refactor helpers, and raw survey archives.

In **PipeTwin-450 `v4.1`** (`SPEC-REL-V4.1`):
- All production physics, data-generation, benchmarking, and visual EDA modules live cleanly in [`engine/`](../../engine/), [`data_generation/`](../../data_generation/), [`benchmarks/`](../../benchmarks/), and [`eda_studio/`](../../eda_studio/).
- The pre-v4 `misc/` scaffolding and large raw survey archives were retired and removed from the public release tree to satisfy repository hygiene and the `< 5 MiB` tracked artifact cap (Gate R-3).
- The canonical 13-point block-valve elevation survey derived from the Algerian Sahara trunkline route is preserved byte-identically in [`data/elevation_profile.csv`](../../data/elevation_profile.csv) (`0.0 m` / `462 m` Inlet to `450,085 m` / `751 m` Outlet).
- Sanitized legacy v3.x root scripts and exploratory notebooks (`extract_stats.py`, `export_to_gdrive.py`, `run_pipeline.sh`, `run_kaggle.sh`, `run_generation_full.sh`, and legacy solver/Colab/Kaggle notebooks) are archived under `archive/legacy_scripts/` (indexed in `archive/README.md`).

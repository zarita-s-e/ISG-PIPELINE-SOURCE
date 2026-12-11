---
id: REF-REPO-INDEX
title: "Repository, Configs, Data & Scripts (docs/repository/)"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
aliases:
  - "Repository Reference Index"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "validate_repo.py"
  - "configs/simulation_config.json"
---

# Repository, Configs, Data & Scripts (`docs/repository/`)

Reference documentation for repository-wide layout, JSON configuration schemas, static field data and pre-computed models, top-level runner scripts and notebooks, dependency pins, and archived `misc/` utilities.

## Contents

| Document | Scope |
|---|---|
| [`layout.md`](layout.md) | Annotated directory tree, subsystem ownership map, and inventory of generated/gitignored directories |
| [`configs.md`](configs.md) | Every key in `configs/simulation_config.json`, readers/writers, shared-state gotchas, and link to modular YAML configs |
| [`data.md`](data.md) | Field CSVs (`elevation_profile.csv`, `scada_transient_317h.csv`), `temperature_shape_model.pkl` PCHIP knots, shipped 50×50 CoolProp `.npz` grid (incl. two-phase viscosity `NaN` region), and sample parquet dataset schemas |
| [`top_level_scripts.md`](top_level_scripts.md) | `validate_repo.py`, `pytest.ini`, archived legacy root runners/notebooks, and validation workflows |
| [`requirements.md`](requirements.md) | Core runtime dependencies in `requirements.txt`, `pyproject.toml` optional extras (`[studio]`, `[colab]`, `[dev]`), AST-verified module import map, and PyArrow/Plotly/Numba version notes |
| [`misc.md`](misc.md) | Retired pre-v4 `misc/` scaffolding, `archive/legacy_scripts/` inventory, and canonical `data/elevation_profile.csv` provenance |

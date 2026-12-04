# Repository, Configs, Data & Scripts (`docs/repository/`)

Reference documentation for repository-wide layout, JSON configuration schemas, static field data and pre-computed models, top-level runner scripts and notebooks, dependency pins, and archived `misc/` utilities.

## Contents

| Document | Scope |
|---|---|
| [`layout.md`](layout.md) | Annotated directory tree, subsystem ownership map, and inventory of generated/gitignored directories |
| [`configs.md`](configs.md) | Every key in `configs/simulation_config.json` and `configs/17-9-26.json`, exact diff, readers/writers, GUI schema drift, and link to modular YAML configs |
| [`data.md`](data.md) | Field CSVs (`BV_x_z.csv`, `KBA-HRM - *.csv`, `TRANSIENT.csv`), `temperature_shape_model.pkl` PCHIP knots, shipped 50×50 CoolProp `.npz` grid (incl. two-phase viscosity `NaN` region), and sample parquet dataset schemas |
| [`top_level_scripts.md`](top_level_scripts.md) | `validate_repo.py`, `pytest.ini`, `extract_stats.py`, `export_to_gdrive.py`, `run_pipeline.sh`, `run_kaggle.sh`, `run_generation_full.sh`, `kaggle_notebook.ipynb`, and `notebooks/*.ipynb` |
| [`requirements.md`](requirements.md) | All 30 pinned packages in `requirements.txt`, AST-verified module import map, unpinned optional dependencies (`streamlit`, `duckdb`, `pydrive2`), and PyArrow/Plotly/Numba version notes |
| [`misc.md`](misc.md) | Pre-refactor monoliths (`ISGpipelineModel ORIGINAL.py`, `GUI ORIGINAL.py`), compatibility shims, AST refactor scripts (do not run), and `Elevation Survey/` archive |

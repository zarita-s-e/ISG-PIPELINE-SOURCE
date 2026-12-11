---
id: REF-REPO-TOP-LEVEL-SCRIPTS
title: "Top-Level Scripts, Validation Suite, Shell Runners & Notebooks"
type: guide
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/benchmark
aliases:
  - "Top-Level Scripts & Runners"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "validate_repo.py"
  - "pytest.ini"
  - "scripts/verify_release.py"
  - "scripts/run_engine_benchmarks.py"
---

# Top-Level Scripts, Validation Suite, Shell Runners & Notebooks

This document provides a complete reference for all Python utilities, test/validation configurations, shell execution wrappers, and Jupyter notebooks at the repository root and under [`notebooks/`](../../notebooks/).

---

## 1. `validate_repo.py` & `pytest.ini` — Non-Intrusive Validation & Test Configuration

### 1.1 `validate_repo.py`

- **Path:** [`validate_repo.py`](../../validate_repo.py)
- **Invocation:**
  ```bash
  ./venv/bin/python validate_repo.py [--skip-pytest] [--skip-e2e]
  ```
- **CLI Flags:**

  | Flag | Meaning |
  |---|---|
  | `--skip-pytest` | Skip executing the headless `pytest` unit/integration suite |
  | `--skip-e2e` | Skip the isolated `tempfile.TemporaryDirectory()` end-to-end simulation/ML/QA smoke test |

- **Validation Stages (`main`):**
  1. **`check_data_and_models()`:** Verifies required keys in [`configs/simulation_config.json`](../../configs/simulation_config.json), loads [`data/elevation_profile.csv`](../../data/elevation_profile.csv) (`x`, `z` schema), reads the anonymized SCADA dataset ([`data/scada_transient_317h.csv`](../../data/scada_transient_317h.csv)), deserializes [`data/temperature_shape_model.pkl`](../../data/temperature_shape_model.pkl) via `joblib.load` and evaluates at $s = 0.5$, and loads the 50×50 CoolProp `.npz` table (`P_grid`, `T_grid`, `rho_grid`, `drho_dp_grid`, `viscosity_grid`, `z_factor_grid`).
  2. **`check_structured_files_and_scripts()`:** Parses every `.json`, `.yaml`/`.yml`, and `.ipynb` file across the repository (excluding `venv/`, `.git/`, caches) and runs `bash -n` syntax checks on shell scripts.
  3. **`check_markdown_links()`:** Strips fenced/inline code blocks and verifies that every relative file link across [`README.md`](../../README.md), [`AGENTS.md`](../../AGENTS.md), and `docs/**/*.md` resolves on disk.
  4. **`run_pytest_suite()`:** Executes `./venv/bin/python -m pytest -q` with `MPLBACKEND=Agg`.
  5. **`run_e2e_smoke()`:** Inside an isolated `tempfile.TemporaryDirectory(prefix="pipetwin_validate_")`, runs:
     - Engine `solve_steady_state` (`fixed_mass_flow=False`) + a 600 s transient `run_pipeline_simulation` run, checking finite pressures, flows, and linepack.
     - 1-scenario Phase 1 generation (`_sample_scenarios` → `run_single_scenario` → `validate_result` → `save_trajectory` → `ManifestManager.flush`) → Phase 2 ML preparation (`run_prepare_ml`) → `qa_analysis.run_qa` (zero `P0` failures) → `extract_stats.compute_ml_stats`.
  6. **Config Immutability & Hygiene Check:** Snapshots SHA-256 digests of `configs/simulation_config.json` and `lookup_tables/geo_kc_calibration_result.html` plus root directory entries before running any checks and verifies identical hashes and zero leftover temp files afterward.

### 1.2 `pytest.ini`

- **Path:** [`pytest.ini`](../../pytest.ini)
- **Settings:**
  - `testpaths = tests data_generation/tests` — discovers both root engine/pipeline/EDA/benchmark/release-gate tests and Phase 1/Phase 2 data-generation tests from a single `pytest` invocation.
  - `norecursedirs = venv docs docs_legacy misc lookup_tables data .*` — prevents test collection from walking virtualenvs, archived scripts in `misc/`, or dataset folders.
  - `addopts = -p no:cacheprovider` — avoids writing `.pytest_cache/` directories during test runs.

---

## 2. `extract_stats.py` — Phase 2 ML Dataset Summary Utility

- **Path:** `extract_stats.py` (also see [`docs/ml_and_analysis/extract_stats.md`](../ml_and_analysis/extract_stats.md)).
- **Invocation:**
  ```bash
  ./venv/bin/python extract_stats.py [--ml-dir dataset_output_ml]
  ```
- **Public API:**
  - `compute_ml_stats(ml_dir: str | Path) -> Dict[str, Any]` — reads `<ml_dir>/ml_manifest.parquet` and `<ml_dir>/*/windows/*.parquet` via `pathlib.Path`, strips the `_windows.parquet` suffix to resolve `scenario_id` → `scenario_family`, and returns a dictionary containing:
    - `manifest_families`: scenario counts per `scenario_family`
    - `total_windows` / `windows_by_family` / `windows_by_split`: distinct `window_id` counts (`wdf["window_id"].nunique()`)
    - `total_rows` / `rows_by_family` / `rows_by_split`: stacked Parquet row counts (`len(wdf)`)
    - `window_schema`: list of `(column_name, dtype_str)` tuples from the first window Parquet file
  - `main(argv=None) -> int` — parses `--ml-dir` (default `"dataset_output_ml"`). If `<ml_dir>/ml_manifest.parquet` does not exist, prints a clean informational message and exits with code `0` rather than raising an unhandled `FileNotFoundError`.

---

## 3. `export_to_gdrive.py` — Dataset Archiver & Google Drive Exporter

- **Path:** `export_to_gdrive.py` (96 lines).
- **Invocation:**
  ```bash
  ./venv/bin/python export_to_gdrive.py \
      [--sim-dir dataset_output] \
      [--ml-dir dataset_output_ml] \
      [--zip-dir kaggle_zips] \
      [--gdrive-folder /content/drive/MyDrive/PipeTwin-450_Outputs]
  ```

### CLI Arguments (`main`, `L79-93`)

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--sim-dir` | `str` | `"dataset_output"` | Relative path (under `project_root`) to Phase 1 physics dataset directory |
| `--ml-dir` | `str` | `"dataset_output_ml"` | Relative path (under `project_root`) to Phase 2 ML-ready dataset directory |
| `--zip-dir` | `str` | `"kaggle_zips"` | Relative path where `.zip` archives are written (gitignored) |
| `--gdrive-folder` | `str` | `"/content/drive/MyDrive/PipeTwin-450_Outputs"` | Destination path on a Colab-mounted Google Drive filesystem |

### Functions

#### `create_dataset_zips(sim_dir: Path, ml_dir: Path, output_zip_dir: Path) -> None` (`L14-33`)

| Parameter | Type | Meaning |
|---|---|---|
| `sim_dir` | `Path` | Source Phase 1 folder; skipped with warning if missing |
| `ml_dir` | `Path` | Source Phase 2 folder; skipped with warning if missing |
| `output_zip_dir` | `Path` | Created via `mkdir(parents=True, exist_ok=True)` |

Compresses `sim_dir` into `<output_zip_dir>/PipeTwin_Dataset_Physics.zip` and `ml_dir` into `<output_zip_dir>/PipeTwin_Dataset_ML_Ready.zip` via `shutil.make_archive(..., "zip", ...)`.

#### `export_to_google_drive(gdrive_target_folder: str, zip_dir: Path) -> None` (`L35-77`)

Executes a 4-tier export fallback chain over `zip_dir.glob("*.zip")`:
1. **Mounted Drive (`L39-48`):** If `Path(gdrive_target_folder).exists()`, copies each `.zip` directly with `shutil.copy2` and returns.
2. **PyDrive2 API (`L52-69`):** Imports `pydrive2.auth.GoogleAuth` + `GoogleDrive`, runs `gauth.CommandLineAuth()` (requires interactive terminal + `client_secrets.json`), and uploads each `.zip` to the user's **Google Drive root** (ignores `gdrive_target_folder`). Note: `pydrive2` is an optional dependency not in `requirements.txt`.
3. **Rclone (`L72-74`):** Runs `os.system(f"rclone copy {zip_dir} gdrive:PipeTwin-450_Outputs/")` (unquoted shell interpolation — quote manually if invoking from a path containing spaces).
4. **Local fallback (`L76-77`):** Prints manual download instructions pointing to `zip_dir`.

---

## 4. Shell Execution Scripts (`*.sh`)

All three bash scripts live at the repository root and must be executed from the repository root.

### 4.1 `run_pipeline.sh` — Canonical Local Two-Phase Runner (66 lines)

- **Usage:** `./run_pipeline.sh [N_SCENARIOS=1000] [WORKERS=8]`
- **Configuration & Directories:**
  - `SIM_CONFIG="data_generation/configs/simulation.yaml"`
  - `ML_CONFIG="data_generation/configs/ml_prep.yaml"`
  - `DATASET_DIR="dataset_output"`, `ML_READY_DIR="dataset_output_ml"`
- **Execution steps:**
  1. `python -m data_generation.cli generate --config "$SIM_CONFIG" --output "$DATASET_DIR" --n-scenarios "$N_SCENARIOS" --workers "$WORKERS" --overwrite` (`L35-40`). Aborts on non-zero exit (`L42-45`).
  2. `python -m data_generation.cli prepare-ml --dataset "$DATASET_DIR" --config "$ML_CONFIG" --output "$ML_READY_DIR"` (`L52-55`). Aborts on non-zero exit (`L57-60`).
- **Status:** Works out-of-the-box when `venv` is active (`source venv/bin/activate`), using `pyarrow` for both Phase 1 and Phase 2 Parquet serialization.

### 4.2 `run_kaggle.sh` — Cloud / Kaggle High-Performance Runner (72 lines)

- **Usage:** `./run_kaggle.sh [N_SCENARIOS=5000] [WORKERS=16] [GDRIVE_TARGET_PATH="/content/drive/MyDrive/PipeTwin-450_Outputs"]`
- **Execution steps & notes:**
  1. `pip install -q pyarrow pandas scipy numpy numba pyyaml plotly duckdb` (`L31`).
  2. Runs `python -m data_generation generate` into `dataset_output` (`L36-41`).
  3. Runs `python -m data_generation prepare-ml` into `dataset_output_ml` (`L51-54`).
     - **Note (`L17`):** Sets `ML_CONFIG="data_generation/configs/simulation.yaml"`, which works because `simulation.yaml` transitively includes both `windows.yaml` and `validation.yaml` (the exact includes of `ml_prep.yaml`).
  4. **Step 4 disabled (`L64-67`):** The `python export_to_gdrive.py ...` invocation is commented out by default; uncomment to create `kaggle_zips/*.zip` and upload to Google Drive.

### 4.3 `run_generation_full.sh` — Exhaustive CLI Flag Reference Template (83 lines)

- **Usage:** Edit variables in-file, then `./run_generation_full.sh` (`set -e` enabled at `L7`).
- **Variables defined:** `CONFIG_FILE="data_generation/configs/simulation.yaml"`, `OUTPUT_DIR="data/full_dataset_run"`, `N_SCENARIOS=5000`, `SEED=42`, `WORKERS=1`, `MAX_FAILURES=0`, plus commented toggle examples for `--dry-run`, `--resume`, `--overwrite`, `--save-full-state`, `--scenario-family`, and `--scenario-file`. Train/validation/test splitting is performed subsequently by Phase 2 (`prepare-ml`) via `ml_prep.yaml`.

---

## 5. Jupyter Notebooks

### 5.1 `kaggle_notebook.ipynb` (Repo Root)

- **Purpose:** 5-cell Colab/Kaggle launcher wrapping `run_kaggle.sh` (valid nbformat v4.2 JSON).
- **Cells:**
  - Cell 0 (Markdown): 3-phase pipeline overview.
  - Cell 1 (Code): `!pip install -q pyarrow pandas scipy numpy numba pyyaml plotly duckdb pydrive2`
  - Cell 2 (Code): Tries `from google.colab import drive; drive.mount('/content/drive')`, falling back to `GDRIVE_OUTPUT_DIR = '/kaggle/working/PipeTwin-450_Outputs'`.
  - Cell 3 (Code): `!bash run_kaggle.sh 5000 16 "$GDRIVE_OUTPUT_DIR"`
  - Cell 4 (Code): Lists `kaggle_zips/*.zip` sizes (note: Step 4 in `run_kaggle.sh` must be uncommented if zip creation is desired).

### 5.2 `notebooks/preprocessing_data.ipynb` (4 cells)

- Exploratory scratch notebook that reads `"Outlet-Inlet-data.csv"` (not present in repository), parses `df['Date'] = pd.to_datetime(df['Date'])`, and sorts chronologically. Historical artifact.

### 5.3 `notebooks/ss.ipynb` (10 cells — Origin of `temperature_shape_model.pkl`)

Research & model-derivation notebook (requires `scikit-learn`, not in `requirements.txt`):
- **Cells 0–2:** Hardcodes Inlet + `BV-1`..`BV-11` + Outlet station coordinates (`x` in km `[0, 37.44, ..., 450.085]`, `z` in m `[462, 465, ..., 751]`) and plots `elevation_profile.csv` (note: `BV-1` is `37.44 km` here vs `3744 m` = `3.744 km` in `data/elevation_profile.csv`).
- **Cells 3–4, 8:** Fits `sklearn.linear_model.LinearRegression` steady-state temperature correlations.
- **Cells 5–6:** Fits a 13-knot `scipy.interpolate.PchipInterpolator` to normalized axial distance $s \in [0, 1]$ vs normalized temperature profile from field survey `T1 = [51.7, 47.2, 41.9, ...]` °C and serializes it with `joblib.dump(..., "temperature_shape_model.pkl")` — this is the exact provenance of `data/temperature_shape_model.pkl`.
- **Cell 7:** Defines `build_heos_mix_string(comp_dict)` for CoolProp `AbstractState("HEOS", ...)`, later incorporated into `engine/PVT_lookup_multicomponent.py`.

---
id: REF-ML-PREP
title: "data_generation.ml_prep.ml_prep — Phase 2 ML Dataset Preparation Orchestrator"
type: architecture
status: active
version: "2.4.0"
updated: "2026-12-11"
tags:
  - pipetwin/architecture
  - pipetwin/training
aliases:
  - "ML Prep Orchestrator"
up: "[[00_MOC_PipeTwin_450]]"
code_refs:
  - "data_generation/ml_prep/ml_prep.py"
  - "data_generation/prepare_ml.py"
---

# `data_generation.ml_prep.ml_prep` — Phase 2 ML Dataset Preparation Orchestrator

**Source:** [ml_prep.py](../../data_generation/ml_prep/ml_prep.py) (488 lines)  
**CLI entry point:** `python -m data_generation prepare-ml` → `cmd_prepare_ml` ([cli.py:330-342](../../data_generation/cli.py#L330-L342))  
**Related modules:** [windows.md](windows.md), [derived_labels.md](derived_labels.md), [coverage.md](coverage.md), [../data_generation/](../data_generation/)

---

## 1. Purpose & Execution Pipeline

`ml_prep.py` implements **Phase 2** of the synthetic data pipeline: converting raw accepted simulation trajectories (`<data_dir>/trajectories/<scenario_id>.parquet` + `<data_dir>/manifest.parquet`) into a split-stratified, leak-free, windowed ML dataset under `<output_dir>` (default `<data_dir>/ml_ready`).

### Seven-stage execution flow (`run_prepare_ml`, lines 434–488)

1. **Manifest filtering** (`:443-457`): Reads `<data_dir>/manifest.parquet` (`engine="fastparquet"`) and filters to rows with `status.str.upper() == "ACCEPTED"` (or `accepted == True` fallback).
2. **Stratified split assignment** (`:459-463`): Calls `assign_splits(sim_manifest_df, config.splitting, seed)` to partition scenarios into `train`, `validation`, and `test`, then runs `validate_split_distributions` (console warnings only).
3. **Directory organization** (`:465-466`): Calls `organize_by_split` in parallel (`multiprocessing.Pool`) to symlink (or `shutil.copy2` fallback) accepted trajectory Parquet files into `<output_dir>/<split>/trajectories/<scenario_id>.parquet`.
4. **Derived scalar labels** (`:468-471`): Calls `compute_all_derived_labels` in parallel using `config.validation.nominal_target_linepack_kg` to compute `critical_pressure_time_s` and `linepack_recovery_time_s` per scenario.
5. **Train-only normalization statistics** (`:473-474`): Calls `compute_and_save_normalization` over **train-split raw trajectories only** (after sensor drift overlay and `net_boundary_flow_kg_s` derivation) and writes `<output_dir>/metadata/normalization.json`.
6. **Sliding-window extraction** (`:476-483`): Calls `extract_all_windows` in parallel to produce `<output_dir>/<split>/windows/<scenario_id>_windows.parquet`, then runs `validate_window_distributions` (console warnings only).
7. **ML manifest write** (`:485-486`): Calls `save_ml_manifest` to left-join `split` and derived labels onto `sim_manifest_df` and write `<output_dir>/ml_manifest.parquet`.

---

## 2. Configuration Consumed

Loaded via `load_ml_prep_config(yaml_path)` ([config.py:385-485](../../data_generation/config.py#L385-L485)) into `MLPrepConfig(windows, splitting, validation)` ([config.py:148-153](../../data_generation/config.py#L148-L153)). The canonical YAML entry point is [ml_prep.yaml](../../data_generation/configs/ml_prep.yaml), which `includes:` [windows.yaml](../../data_generation/configs/windows.yaml) and [validation.yaml](../../data_generation/configs/validation.yaml).

| Config path / CLI arg | Dataclass field | Type | Shipped default | Used by |
|---|---|---|---|---|
| `--dataset` (CLI `:432`) | `data_dir` | `Path` | *required* | `run_prepare_ml` |
| `--config` (CLI `:438`) | `config` | `MLPrepConfig` | *required* | `cmd_prepare_ml` |
| `--output` (CLI `:441`) | `output_dir` | `Path` | `<dataset>/ml_ready` | `cmd_prepare_ml` (`:338`) |
| `--seed` (CLI `:444`) | `seed` | `int` | `42` | `assign_splits` (`:30`) |
| `splitting.train` | `SplittingConfig.train` | `float` | `0.7` (`windows.yaml:7`) | `assign_splits` (`:33`) |
| `splitting.validation` | `SplittingConfig.validation` | `float` | `0.15` (`windows.yaml:8`) | `assign_splits` (`:34`) |
| `splitting.test` | `SplittingConfig.test` | `float` | `0.15` (`windows.yaml:9`) | `assign_splits` (`:35`) |
| `windows.*` | `WindowsConfig` | `float` × 4 | `60 / 1440 / 15 min`, `dt=60 s` | `extract_all_windows` → `generate_windows` |
| `linepack_bounds.nominal_target_kg` | `ValidationConfig.nominal_target_linepack_kg` | `float` (kg) | `28300115.6` (`validation.yaml:20`, fallback `:469`) | `run_prepare_ml` (`:470`) → `compute_linepack_recovery_time` |

> [!NOTE]
> `load_ml_prep_config` parses all 27 fields of `ValidationConfig` (`config.py:405-483`), but Phase 2 only ever reads `config.validation.nominal_target_linepack_kg` (`ml_prep.py:470`). Similarly, `windows.yaml:10-16` defines `noise:` and `units:` keys that `load_ml_prep_config` ignores completely.

---

## 3. Public & Private Functions

### 3.1 `run_prepare_ml` (`ml_prep.py:434-488`)

```python
def run_prepare_ml(
    data_dir: Path, output_dir: Path, config: MLPrepConfig, seed: int
) -> None
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `data_dir` | `Path \| str` | — | *required* | Phase 1 dataset directory containing `manifest.parquet` and `trajectories/*.parquet`. |
| `output_dir` | `Path \| str` | — | *required* | Destination directory for split folders, `metadata/normalization.json`, and `ml_manifest.parquet`. |
| `config` | `MLPrepConfig` | — | *required* | Parsed `windows`, `splitting`, and `validation` settings. |
| `seed` | `int` | — | *required* | Seed passed to `assign_splits` (`np.random.seed(seed)`). |

**Returns:** `None`. Prints progress milestones to stdout; returns early (`:445-447`) with `"Error: manifest.parquet not found."` (exit code 0, no exception) if `<data_dir>/manifest.parquet` is missing.

---

### 3.2 `assign_splits` (`ml_prep.py:23-95`)

```python
def assign_splits(
    sim_manifest_df: pd.DataFrame, splitting_config, seed: int
) -> pd.DataFrame
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `sim_manifest_df` | `pd.DataFrame` | — | *required* | Accepted manifest rows; must contain `scenario_id`, `scenario_family`, `history_pattern`. |
| `splitting_config` | `SplittingConfig` | dimensionless | *required* | Raw weights `.train`, `.validation`, `.test` (need not sum to 1; normalized internally). |
| `seed` | `int` | — | *required* | Passed to `np.random.seed(seed)` (`:30`). |

**Returns:** `pd.DataFrame` with columns `["scenario_id", "split"]` (`split` $\in \{\text{"train"}, \text{"validation"}, \text{"test"}\}$), row count equal to `len(sim_manifest_df)` (or empty 2-column DataFrame if `sim_manifest_df` is empty, `:92-93`).

**Algorithm & Equations:**

1. **Normalize split fractions** (`:33-40`):
   $$f_{\text{train}} = \frac{w_{\text{train}}}{w_{\text{train}} + w_{\text{val}} + w_{\text{test}}}, \quad f_{\text{val}} = \frac{w_{\text{val}}}{\sum w}, \quad f_{\text{test}} = \frac{w_{\text{test}}}{\sum w}$$
2. **Build composite stratification key** (`:43`):
   `stratify_key = scenario_family + "_" + history_pattern`.
3. **Two-tier singleton/small-stratum collapsing** (`:46-56`):
   - Pass 1: Any `stratify_key` with count $< 3$ is replaced by its `scenario_family` (`:47-51`).
   - Pass 2: Recompute counts; any remaining `stratify_key` with count $< 3$ is collapsed into `"Other"` (`:53-56`).
4. **Per-stratum allocation** (`:60-90`, iterated in sorted `groupby("stratify_key")` order):
   For stratum size $n$:
   $$n_{\text{train}} = \operatorname{round}(f_{\text{train}} \cdot n), \qquad n_{\text{val}} = \operatorname{round}(f_{\text{val}} \cdot n)$$
   Small-stratum floor guards when $n \ge 3$ (`:66-75`):
   - If $n_{\text{train}} = 0 \Rightarrow n_{\text{train}} \leftarrow 1$.
   - If $n_{\text{val}} = 0 \Rightarrow n_{\text{val}} \leftarrow 1$.
   - Let $n_{\text{test}} = n - n_{\text{train}} - n_{\text{val}}$. If $n_{\text{test}} = 0$ and $n \ge 4$, borrow 1 from train: $n_{\text{train}} \leftarrow \max(1, n_{\text{train}} - 1)$.
   - Note: for $n = 3$ with `0.7 / 0.15 / 0.15`, $\operatorname{round}(2.1)=2$, $\operatorname{round}(0.45)=0 \to 1$, so $n_{\text{train}}=2, n_{\text{val}}=1, n_{\text{test}}=0$ (no test sample for $n=3$ because the borrow guard requires $n \ge 4$). For $n < 3$ (e.g., total dataset size 1 or 2 collapsed into `"Other"`), `n_train` and `n_val` use raw rounding with no floor.
5. **Shuffle & slice** (`:77-89`): Copy group index array, shuffle in-place via `np.random.shuffle(indices)`, assign `[:n_train]` $\to$ `"train"`, `[n_train:n_train+n_val]` $\to$ `"validation"`, remainder $\to$ `"test"`.

---

### 3.3 `compute_derived_features` (`ml_prep.py:162-181`)

```python
def compute_derived_features(trajectory_df: pd.DataFrame) -> pd.DataFrame
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `trajectory_df` | `pd.DataFrame` | SI | *required* | Raw or drift-adjusted scenario trajectory DataFrame. |

**Returns:** Copy of `trajectory_df` with derived column `net_boundary_flow_kg_s` appended when both `inlet_flow_kg_s` and `outlet_flow_kg_s` exist (`:179-180`):

$$\dot{m}_{\text{net}}(t) = \dot{m}_{\text{inlet}}(t) - \dot{m}_{\text{outlet}}(t) \quad [\text{kg/s}]$$

Positive values correspond to linepack accumulation ($\mathrm{d}M/\mathrm{d}t > 0$); negative values correspond to linepack depletion.

> [!NOTE]
> Lines `169-177` apply `df.rename(columns=rename_map)` where every key maps to itself (`"inlet_pressure_Pa": "inlet_pressure_Pa"`, etc.) — a vestigial no-op left over from the `inlet_*`/`outlet_*` $\to$ `inlet_*`/`outlet_*` refactor.

---

### 3.4 `organize_by_split` & `_process_single_split_copy` (`ml_prep.py:117-129, 184-215`)

```python
def organize_by_split(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    source_dir: Path,
    output_dir: Path,
) -> None

def _process_single_split_copy(args: tuple) -> None
# args = (scenario_id, split, source_dir, output_dir)
```

- Creates `<output_dir>/{train,validation,test}/trajectories/` (`:196-197`).
- Inner-joins `sim_manifest_df` with `split_assignments` on `scenario_id` (`:199`).
- Spawns `min(len(tasks), max(1, os.cpu_count() or 4))` workers via `multiprocessing.Pool` (`:208-211`; runs serially if 1 worker).
- Each worker (`_process_single_split_copy`, `:117-128`) resolves `src = <source_dir>/trajectories/<scenario_id>.parquet` and links `dst = <output_dir>/<split>/trajectories/<scenario_id>.parquet`:
  - Removes any existing file or broken symlink at `dst` (`:123-124`).
  - Calls `os.symlink(src.resolve(), dst)` (`:126`), falling back to `shutil.copy2(src, dst)` on `OSError` / `NotImplementedError` (e.g. Windows without symlink privilege).

---

### 3.5 `compute_all_derived_labels` & `_process_single_label_task` (`ml_prep.py:98-115, 131-159`)

```python
def compute_all_derived_labels(
    sim_manifest_df: pd.DataFrame, data_dir: Path, nominal_target_linepack_kg: float
) -> pd.DataFrame

def _process_single_label_task(args: tuple) -> dict | None
# args = (scenario_id, data_dir, nominal_target_linepack_kg)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `sim_manifest_df` | `pd.DataFrame` | — | *required* | Accepted scenario rows (`scenario_id` column). |
| `data_dir` | `Path` | — | *required* | Directory containing `trajectories/<scenario_id>.parquet`. |
| `nominal_target_linepack_kg` | `float` | kg | *required* | Nominal pipeline inventory $M_{\text{nom}}$ passed to `compute_linepack_recovery_time`. |

**Returns:** `pd.DataFrame` with columns `["scenario_id", "critical_pressure_time_s", "linepack_recovery_time_s"]` (`float` seconds or `NaN`/`None` where event does not occur). Missing trajectory files return `None` from the worker and are filtered out (`:114, 154`). Uses `mp.Pool` sized to `min(len(tasks), max(1, os.cpu_count() or 4))`. See [derived_labels.md](derived_labels.md) for exact label math.

---

### 3.6 `compute_and_save_normalization` (`ml_prep.py:217-269`)

```python
def compute_and_save_normalization(
    output_dir: Path, split_assignments: pd.DataFrame, source_dir: Path
) -> None
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `output_dir` | `Path` | — | *required* | Writes `<output_dir>/metadata/normalization.json`. |
| `split_assignments` | `pd.DataFrame` | — | *required* | Output of `assign_splits`; filters `split == "train"`. |
| `source_dir` | `Path` | — | *required* | Directory containing `trajectories/<scenario_id>.parquet`. |

**Step-by-step algorithm:**

1. Select `scenario_id`s where `split == "train"` (`:227-229`). If none exist on disk, return early without creating `normalization.json` (`:243-244`).
2. Load each train trajectory sequentially (`pd.read_parquet(..., engine="fastparquet")`, `:235`).
3. **Measurement drift overlay** (`:238-239`): if `"inlet_drift_kg_s"` is in `df.columns`:
   $$\dot{m}_{\text{inlet}}^{\text{obs}}(t) \leftarrow \dot{m}_{\text{inlet}}(t) + \epsilon_{\text{drift}}$$
4. Concatenate all train trajectories (`pd.concat(..., ignore_index=True)`, `:246`) and call `compute_derived_features(combined)` (`:247`) to append `net_boundary_flow_kg_s` (using the **drifted** `inlet_flow_kg_s`).
5. Exclude time columns `{"time_s", "time"}` (`:249-250`). For every remaining numeric column $c$ (`pd.api.types.is_numeric_dtype`), compute (`:254-262`):
   ```json
   {
     "<column_name>": {
       "mean": 6657068.981827008,
       "std":  472779.98292488884,
       "min":  6095645.369518019,
       "max":  7142588.245622355,
       "p05":  6185432.308587405,
       "p95":  7129715.492693659
     }
   }
   ```
   where `std` is pandas sample standard deviation (`ddof=1`) and `p05`/`p95` use linear quantile interpolation (`quantile(0.05)`, `quantile(0.95)`).
6. Write JSON (`indent=4`) to `<output_dir>/metadata/normalization.json` (`:264-268`).

**Important properties of `normalization.json`:**
- **Native solver grid, not uniform grid:** Statistics are computed over raw adaptive-timestep rows from SciPy `RK45`, **not** the 60 s resampled grid used in `windows.py`. Stiff transient regions where the ODE solver takes denser steps carry proportionally higher weight in `mean`/`std`/`p05`/`p95`.
- **No `delta_*` entries:** Only absolute trajectory columns appear (11 keys for boundary-only runs: `inlet_pressure_Pa`, `inlet_flow_kg_s`, `inlet_temperature_K`, `outlet_pressure_Pa`, `outlet_flow_kg_s`, `outlet_temperature_K`, `linepack_kg`, `roughness_multiplier`, `kc_multiplier`, `inlet_drift_kg_s`, `net_boundary_flow_kg_s`; plus `P_node_*`, `F_seg_*`, `T_node_*` when `--save-full-state` was used — 90 keys in `test_dataset_full_state`). Downstream trainers must compute $\Delta P$ target scaling from training windows themselves.
- **Unnormalized storage:** Neither trajectories nor window Parquet files are scaled; all values remain in physical SI units.

---

### 3.7 `extract_all_windows` & `_process_single_window_scenario` (`ml_prep.py:340-414`)

```python
def extract_all_windows(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    windows_config: WindowsConfig,
    source_dir: Path,
    output_dir: Path,
    n_workers: int = 0,
) -> Tuple[int, pd.DataFrame]

def _process_single_window_scenario(args: tuple) -> Tuple[int, list[dict]]
# args = (scenario_id, split, seed, windows_config, source_dir, output_dir)
```

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `sim_manifest_df` | `pd.DataFrame` | — | *required* | Accepted manifest rows; optional `seed` column supplies per-scenario RNG seed (default `42`, `:387`). |
| `split_assignments` | `pd.DataFrame` | — | *required* | `["scenario_id", "split"]` mapping. |
| `windows_config` | `WindowsConfig` | — | *required* | Passed to `generate_windows`. |
| `source_dir` | `Path` | — | *required* | Raw dataset root (`trajectories/<scenario_id>.parquet`). |
| `output_dir` | `Path` | — | *required* | Writes `<output_dir>/<split>/windows/<scenario_id>_windows.parquet`. |
| `n_workers` | `int` | — | `0` | Worker count (`<= 0` $\Rightarrow$ `max(1, os.cpu_count() or 4)`). Not exposed on CLI or `run_prepare_ml`. |

**Returns:** `(total_windows, meta_df)` where `total_windows: int` is the total extracted window count across all splits and `meta_df: pd.DataFrame` has columns `["split", "window_class"]` (one row per extracted window, empty DataFrame if `total_windows == 0`).

**Per-scenario worker steps (`_process_single_window_scenario`, `:340-361`):**
1. Read `<source_dir>/trajectories/<scenario_id>.parquet` (`engine="fastparquet"`). Return `(0, [])` if missing.
2. Apply `inlet_flow_kg_s += inlet_drift_kg_s` if `inlet_drift_kg_s` present (`:352-353`).
3. Call `compute_derived_features(df)` (`:355`).
4. Call `generate_windows(df, scenario_id, windows_config, seed=seed)` (`:357`) and `save_windows(windows, dst)` (`:358`).

---

### 3.8 Post-Split Validation Helpers (`ml_prep.py:271-337`)

```python
def validate_split_distributions(
    sim_manifest_df: pd.DataFrame, split_assignments: pd.DataFrame
) -> None  # lines 271-306

def validate_window_distributions(meta_df: pd.DataFrame) -> None  # lines 308-337
```

Both functions are **advisory only** (print `WARNING: ...` to stdout; never raise or abort):

- **`validate_split_distributions`**: For each `split` and `scenario_family`, compares split proportion $p_s$ against overall proportion $p_{\text{all}}$. Prints warning iff:
  $$|p_{\text{all}} - p_s| > 0.025 \quad \text{AND} \quad |p_{\text{all}} N_s - p_s N_s| > \max(3.0,\; 0.05\,N_s)$$
- **`validate_window_distributions`**: For each `split` and `window_class` (`steady_state`, `mild_transient`, `heavy_transient`), prints warning iff:
  $$|p_{\text{all}} - p_s| > 0.15 \quad \text{AND} \quad |p_{\text{all}} W_s - p_s W_s| > 5.0$$

---

### 3.9 `save_ml_manifest` (`ml_prep.py:417-431`)

```python
def save_ml_manifest(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    labels_df: pd.DataFrame,
    output_dir: Path,
) -> None
```

Left-joins `split_assignments` and `labels_df` onto `sim_manifest_df` on `scenario_id` and writes `<output_dir>/ml_manifest.parquet` (using pandas default Parquet engine `pyarrow`). The output table has **27 columns**: the 24 Phase 1 manifest columns ([manifest.py:51-76](../../data_generation/simulation/manifest.py#L51-L76)) plus `split`, `critical_pressure_time_s`, and `linepack_recovery_time_s`.

---

## 4. Output Directory Layout (`ml_ready/`)

Verified against `test_dataset_5/ml_ready`:

```text
<output_dir>/                                  # default: <data_dir>/ml_ready
├── ml_manifest.parquet                        # 27 cols: Phase 1 manifest + split + 2 derived labels
├── metadata/
│   └── normalization.json                     # Train-only {mean, std, min, max, p05, p95} per col
├── train/
│   ├── trajectories/<scenario_id>.parquet     # Symlinks to <data_dir>/trajectories/*.parquet
│   └── windows/<scenario_id>_windows.parquet  # Flattened 3-partition window tables
├── validation/
│   ├── trajectories/<scenario_id>.parquet
│   └── windows/<scenario_id>_windows.parquet
└── test/
    ├── trajectories/<scenario_id>.parquet
    └── windows/<scenario_id>_windows.parquet
```

---

## 5. Usage & Worked Example

### CLI invocation
```bash
./venv/bin/python -m data_generation prepare-ml \
  --dataset test_dataset_5 \
  --config data_generation/configs/ml_prep.yaml \
  --output test_dataset_5/ml_ready \
  --seed 42
```

### Python API example (splitting & feature derivation)
```python
import pandas as pd
from data_generation.config import load_ml_prep_config
from data_generation.ml_prep.ml_prep import assign_splits, compute_derived_features

cfg = load_ml_prep_config("data_generation/configs/ml_prep.yaml")
manifest = pd.read_parquet("test_dataset_5/manifest.parquet")          # 3 ACCEPTED rows
splits = assign_splits(manifest, cfg.splitting, seed=42)
# -> scenario_id  split (2 train, 1 validation, 0 test for n=3 in collapsed 'Other' stratum)

traj = pd.read_parquet("test_dataset_5/trajectories/S000000.parquet")
traj = compute_derived_features(traj)
assert "net_boundary_flow_kg_s" in traj.columns
```

---

## 6. Edge Cases & Known Bugs

1. **`engine="fastparquet"` hardcoded in four `pd.read_parquet` calls (`:103, 235, 349, 449`), but `fastparquet` is NOT in `requirements.txt` or `./venv`:** Running `python -m data_generation prepare-ml` in the shipped `./venv` (which has `pyarrow==25.0.1` only) immediately raises `ImportError: Import fastparquet failed`. Meanwhile, all `to_parquet` calls (`:431`, `windows.py:370`, `manifest.py:101`) omit `engine=` and thus write with `pyarrow`. Install `fastparquet` or remove `engine="fastparquet"` before running `prepare-ml`.
2. **Inconsistent drift overlay in `compute_all_derived_labels` (`:103-108`):** Both `compute_and_save_normalization` (`:238-239`) and `_process_single_window_scenario` (`:352-353`) add `inlet_drift_kg_s` to `inlet_flow_kg_s` before calling `compute_derived_features`. `_process_single_label_task` (`:103-104`) does **not** — harmless today because neither derived label reads `inlet_flow_kg_s`, but any future flow-based label added there will see un-drifted flow.
3. **Symlinked `<split>/trajectories/*.parquet` do NOT have drift applied or `net_boundary_flow_kg_s` added:** `organize_by_split` symlinks the raw Phase 1 files directly (`:126`), whereas `normalization.json` and `<split>/windows/*.parquet` include drift + `net_boundary_flow_kg_s`.
4. **Global NumPy RNG state mutation (`:30`):** `assign_splits` calls `np.random.seed(seed)`, mutating process-global legacy RNG state rather than using an isolated `np.random.default_rng(seed)`.
5. **Memory spike in `compute_and_save_normalization` (`:232-246`):** Loads and `pd.concat`s **every** train trajectory into a single in-memory DataFrame. For 1 000 full-state scenarios (~23 000 steps × 90 float64 columns each), `combined` exceeds ~12 GB RAM.
6. **Zero-accepted-scenarios silent completion:** On `test_dataset` (where all 3 scenarios are `REJECTED`), `run_prepare_ml` creates empty `{train,validation,test}/{trajectories,windows}` directories and an empty `ml_manifest.parquet`, skips `normalization.json` (`:243-244`), and prints `"ML dataset preparation complete."`.

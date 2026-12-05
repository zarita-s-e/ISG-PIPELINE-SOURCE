# ==============================================================================
# ML DATASET PREPARATION MODULE
# Central Phase 2 orchestrator module for ML dataset preparation.
# Operates on raw simulation output to produce an ML-ready dataset.
# ==============================================================================

import os
import json
import shutil
from pathlib import Path
import pandas as pd
import numpy as np

from .derived_labels import (
    compute_critical_pressure_time,
    compute_linepack_recovery_time,
)
from .windows import generate_windows, save_windows
from ..config import MLPrepConfig
from typing import Tuple


def assign_splits(
    sim_manifest_df: pd.DataFrame, splitting_config, seed: int
) -> pd.DataFrame:
    """
    Performs stratified split assignment, ensuring each scenario_family is
    proportionally represented in train/val/test.
    """
    np.random.seed(seed)
    df = sim_manifest_df.copy()

    train_frac = splitting_config.train
    val_frac = splitting_config.validation
    test_frac = splitting_config.test

    total = train_frac + val_frac + test_frac
    train_frac /= total
    val_frac /= total
    test_frac /= total

    # Create composite key
    df["stratify_key"] = df["scenario_family"] + "_" + df["history_pattern"]

    # Singleton handling
    counts = df["stratify_key"].value_counts()
    for key, count in counts.items():
        if count < 3:
            mask = df["stratify_key"] == key
            dominant_family = df.loc[mask, "scenario_family"].iloc[0]
            df.loc[mask, "stratify_key"] = dominant_family

    counts = df["stratify_key"].value_counts()
    for key, count in counts.items():
        if count < 3:
            df.loc[df["stratify_key"] == key, "stratify_key"] = "Other"

    split_assignments = []

    for family, group in df.groupby("stratify_key"):
        n = len(group)
        n_train = int(np.round(train_frac * n))
        n_val = int(np.round(val_frac * n))

        # Ensure at least 1 per split if n >= 3
        if n >= 3:
            if n_train == 0:
                n_train = 1
            if n_val == 0:
                n_val = 1
            n_test = n - n_train - n_val
            if n_test == 0 and n >= 4:
                n_train = max(
                    1, n_train - 1
                )  # Borrow from train to ensure test coverage

        indices = group.index.values.copy()
        np.random.shuffle(indices)

        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]

        temp_df = pd.DataFrame(index=indices)
        temp_df["scenario_id"] = group.loc[indices, "scenario_id"]
        temp_df["split"] = "test"
        temp_df.loc[train_idx, "split"] = "train"
        temp_df.loc[val_idx, "split"] = "validation"

        split_assignments.append(temp_df)

    if not split_assignments:
        return pd.DataFrame(columns=["scenario_id", "split"])
    res = pd.concat(split_assignments).reset_index(drop=True)
    return res[["scenario_id", "split"]]


def _process_single_label_task(args):
    scenario_id, data_dir, nominal_target_linepack_kg = args
    traj_path = Path(data_dir) / "trajectories" / f"{scenario_id}.parquet"

    if traj_path.exists():
        df = pd.read_parquet(traj_path)
        df = compute_derived_features(df)

        crit_time = compute_critical_pressure_time(df)
        rec_time = compute_linepack_recovery_time(df, nominal_target_linepack_kg)

        return {
            "scenario_id": scenario_id,
            "critical_pressure_time_s": crit_time,
            "linepack_recovery_time_s": rec_time,
        }
    return None


def _process_single_split_copy(args):
    scenario_id, split, source_dir, output_dir = args
    src = Path(source_dir) / "trajectories" / f"{scenario_id}.parquet"
    dst = Path(output_dir) / split / "trajectories" / f"{scenario_id}.parquet"

    if src.exists():
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            os.symlink(src.resolve(), dst)
        except (OSError, NotImplementedError):
            shutil.copy2(src, dst)


def compute_all_derived_labels(
    sim_manifest_df: pd.DataFrame, data_dir: Path, nominal_target_linepack_kg: float
) -> pd.DataFrame:
    """
    Computes derived labels for each accepted scenario concurrently.
    """
    data_dir = Path(data_dir)
    tasks = [
        (row["scenario_id"], data_dir, nominal_target_linepack_kg)
        for _, row in sim_manifest_df.iterrows()
    ]

    results = []
    if tasks:
        import multiprocessing as mp

        num_processes = min(len(tasks), max(1, os.cpu_count() or 4))
        if num_processes > 1:
            with mp.Pool(processes=num_processes) as pool:
                res = pool.map(_process_single_label_task, tasks)
        else:
            res = [_process_single_label_task(t) for t in tasks]

        results = [r for r in res if r is not None]

    return pd.DataFrame(
        results,
        columns=["scenario_id", "critical_pressure_time_s", "linepack_recovery_time_s"],
    )


def compute_derived_features(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds derived features like net_boundary_flow_kg_s to the trajectory dataframe.
    Also renames physical bounds to inlet and outlet for the ML phase.
    """
    df = trajectory_df.copy()

    rename_map = {
        "inlet_pressure_Pa": "inlet_pressure_Pa",
        "inlet_flow_kg_s": "inlet_flow_kg_s",
        "inlet_temperature_K": "inlet_temperature_K",
        "outlet_pressure_Pa": "outlet_pressure_Pa",
        "outlet_flow_kg_s": "outlet_flow_kg_s",
        "outlet_temperature_K": "outlet_temperature_K",
    }
    df = df.rename(columns=rename_map)

    if "inlet_flow_kg_s" in df.columns and "outlet_flow_kg_s" in df.columns:
        df["net_boundary_flow_kg_s"] = df["inlet_flow_kg_s"] - df["outlet_flow_kg_s"]
    return df


def organize_by_split(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    source_dir: Path,
    output_dir: Path,
) -> None:
    """
    Organizes files into a split-aware directory structure via symlinks or copies in parallel.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    for split in ["train", "validation", "test"]:
        (output_dir / split / "trajectories").mkdir(parents=True, exist_ok=True)

    merged = sim_manifest_df.merge(split_assignments, on="scenario_id", how="inner")
    tasks = [
        (row["scenario_id"], row["split"], source_dir, output_dir)
        for _, row in merged.iterrows()
    ]

    if tasks:
        import multiprocessing as mp

        num_processes = min(len(tasks), max(1, os.cpu_count() or 4))
        if num_processes > 1:
            with mp.Pool(processes=num_processes) as pool:
                pool.map(_process_single_split_copy, tasks)
        else:
            for t in tasks:
                _process_single_split_copy(t)


def compute_and_save_normalization(
    output_dir: Path, split_assignments: pd.DataFrame, source_dir: Path
) -> None:
    """
    Reads train-split trajectories, computes statistics for non-time columns,
    and saves to metadata/normalization.json.
    """
    output_dir = Path(output_dir)
    source_dir = Path(source_dir)

    train_scenarios = split_assignments[split_assignments["split"] == "train"][
        "scenario_id"
    ]
    train_dfs = []

    for scenario_id in train_scenarios:
        traj_path = source_dir / "trajectories" / f"{scenario_id}.parquet"
        if traj_path.exists():
            df = pd.read_parquet(traj_path)
            
            # Apply measurement overlay (sensor drift calibration error)
            if "inlet_drift_kg_s" in df.columns:
                df["inlet_flow_kg_s"] += df["inlet_drift_kg_s"]
                
            train_dfs.append(df)

    if not train_dfs:
        return

    combined = pd.concat(train_dfs, ignore_index=True)
    combined = compute_derived_features(combined)

    time_cols = {"time_s", "time"}
    cols_to_norm = [c for c in combined.columns if c not in time_cols]

    stats = {}
    for c in cols_to_norm:
        if pd.api.types.is_numeric_dtype(combined[c]):
            stats[c] = {
                "mean": float(combined[c].mean()),
                "std": float(combined[c].std()),
                "min": float(combined[c].min()),
                "max": float(combined[c].max()),
                "p05": float(combined[c].quantile(0.05)),
                "p95": float(combined[c].quantile(0.95)),
            }

    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    with open(meta_dir / "normalization.json", "w") as f:
        json.dump(stats, f, indent=4)


def validate_split_distributions(
    sim_manifest_df: pd.DataFrame, split_assignments: pd.DataFrame
) -> None:
    """
    Post-Split Validation for scenario families.
    Verifies that the train, validation, and test sets have similar distributions of scenario_family.
    """
    merged = sim_manifest_df.merge(split_assignments, on="scenario_id")
    splits = ["train", "validation", "test"]

    overall_dist = merged["scenario_family"].value_counts(normalize=True)

    for split in splits:
        split_data = merged[merged["split"] == split]
        if len(split_data) == 0:
            continue

        split_dist = split_data["scenario_family"].value_counts(normalize=True)

        for family, overall_pct in overall_dist.items():
            split_pct = split_dist.get(family, 0.0)
            diff = abs(overall_pct - split_pct)

            if diff > 0.025:
                # For tiny datasets, 1 count difference is often >2.5%.
                # Issue warning if deviation exists, or fail if large dataset deviates significantly.
                expected_count = overall_pct * len(split_data)
                actual_count = split_pct * len(split_data)
                allowed_diff = max(3.0, 0.05 * len(split_data))
                if abs(expected_count - actual_count) > allowed_diff:
                    print(
                        f"WARNING: Post-Split Validation Warning! "
                        f"Scenario Family '{family}' in split '{split}' deviates by {diff*100:.1f}%. "
                        f"Overall: {overall_pct*100:.1f}%, Split: {split_pct*100:.1f}%"
                    )


def validate_window_distributions(meta_df: pd.DataFrame) -> None:
    """
    Post-Split Validation for extracted window classes.
    """
    if meta_df.empty:
        return

    overall_dist = meta_df["window_class"].value_counts(normalize=True)
    splits = meta_df["split"].unique()

    for split in splits:
        split_data = meta_df[meta_df["split"] == split]
        if len(split_data) == 0:
            continue

        split_dist = split_data["window_class"].value_counts(normalize=True)

        for wclass, overall_pct in overall_dist.items():
            split_pct = split_dist.get(wclass, 0.0)
            diff = abs(overall_pct - split_pct)

            if diff > 0.15:
                expected_count = overall_pct * len(split_data)
                actual_count = split_pct * len(split_data)
                if abs(expected_count - actual_count) > 5.0:
                    print(
                        f"WARNING: Window Class Distribution Validation Failed! "
                        f"Class '{wclass}' in split '{split}' deviates by {diff*100:.1f}%. "
                        f"Overall: {overall_pct*100:.1f}%, Split: {split_pct*100:.1f}%"
                    )


def _process_single_window_scenario(args):
    """Worker task for processing a single trajectory file for window extraction."""
    scenario_id, split, seed, windows_config, source_dir, output_dir = args
    src = source_dir / "trajectories" / f"{scenario_id}.parquet"
    dst = output_dir / split / "windows" / f"{scenario_id}_windows.parquet"

    if not src.exists():
        return 0, []

    df = pd.read_parquet(src)
    
    # Apply measurement overlay (sensor drift calibration error)
    if "inlet_drift_kg_s" in df.columns:
        df["inlet_flow_kg_s"] += df["inlet_drift_kg_s"]
        
    df = compute_derived_features(df)

    windows = generate_windows(df, scenario_id, windows_config, seed=seed)
    save_windows(windows, dst)

    meta = [{"split": split, "window_class": w.window_class} for w in windows]
    return len(windows), meta


def extract_all_windows(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    windows_config,
    source_dir: Path,
    output_dir: Path,
    n_workers: int = 0,
) -> Tuple[int, pd.DataFrame]:
    """
    Extracts feature windows from trajectories for the ML dataset using multiprocessing.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    for split in ["train", "validation", "test"]:
        (output_dir / split / "windows").mkdir(parents=True, exist_ok=True)

    merged = sim_manifest_df.merge(split_assignments, on="scenario_id", how="inner")

    tasks = []
    for _, row in merged.iterrows():
        scenario_id = row["scenario_id"]
        split = row["split"]
        scenario_seed = int(row.get("seed", 42)) if "seed" in row.index else 42
        tasks.append(
            (scenario_id, split, scenario_seed, windows_config, source_dir, output_dir)
        )

    total_windows = 0
    window_meta = []

    if tasks:
        import multiprocessing as mp

        worker_count = (
            n_workers if n_workers > 0 else max(1, os.cpu_count() or 4)
        )
        num_processes = min(len(tasks), worker_count)

        if num_processes > 1:
            with mp.Pool(processes=num_processes) as pool:
                results = pool.map(_process_single_window_scenario, tasks)
        else:
            results = [_process_single_window_scenario(t) for t in tasks]

        for num_w, meta_list in results:
            total_windows += num_w
            window_meta.extend(meta_list)

    meta_df = pd.DataFrame(window_meta)
    return total_windows, meta_df


def save_ml_manifest(
    sim_manifest_df: pd.DataFrame,
    split_assignments: pd.DataFrame,
    labels_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Merges manifest with split assignments and derived labels, saving as ml_manifest.parquet.
    """
    output_dir = Path(output_dir)

    merged = sim_manifest_df.merge(split_assignments, on="scenario_id", how="left")
    merged = merged.merge(labels_df, on="scenario_id", how="left")

    merged.to_parquet(output_dir / "ml_manifest.parquet")


def run_prepare_ml(
    data_dir: Path, output_dir: Path, config: MLPrepConfig, seed: int
) -> None:
    """
    Top-level orchestrator that executes the ML dataset preparation pipeline.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    print("Reading simulation manifest...")
    manifest_path = data_dir / "manifest.parquet"
    if not manifest_path.exists():
        print("Error: manifest.parquet not found.")
        return

    sim_manifest_df = pd.read_parquet(manifest_path)

    # Filter for accepted scenarios if the column exists
    if "status" in sim_manifest_df.columns:
        sim_manifest_df = sim_manifest_df[
            sim_manifest_df["status"].str.upper() == "ACCEPTED"
        ]
    elif "accepted" in sim_manifest_df.columns:
        sim_manifest_df = sim_manifest_df[sim_manifest_df["accepted"] == True]

    print("Assigning splits...")
    splits = assign_splits(sim_manifest_df, config.splitting, seed)

    print("Validating scenario split distributions...")
    validate_split_distributions(sim_manifest_df, splits)

    print("Organizing files by split...")
    organize_by_split(sim_manifest_df, splits, data_dir, output_dir)

    print("Computing derived labels...")
    # nominal target linepack is in the validation section of GenerationConfig
    nominal_target = config.validation.nominal_target_linepack_kg
    labels_df = compute_all_derived_labels(sim_manifest_df, data_dir, nominal_target)

    print("Computing normalization statistics...")
    compute_and_save_normalization(output_dir, splits, data_dir)

    print("Extracting windows...")
    num_windows, window_meta_df = extract_all_windows(
        sim_manifest_df, splits, config.windows, data_dir, output_dir
    )
    print(f"Extracted {num_windows} total windows.")

    print("Validating window class distributions...")
    validate_window_distributions(window_meta_df)

    print("Saving ML manifest...")
    save_ml_manifest(sim_manifest_df, splits, labels_df, output_dir)

    print("ML dataset preparation complete.")

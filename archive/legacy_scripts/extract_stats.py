#!/usr/bin/env python3
"""Compute and display scenario family and sliding-window statistics for a Phase 2 ML dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd


def compute_ml_stats(ml_dir: Union[str, Path]) -> Dict[str, Any]:
    """Compute manifest family counts, unique window counts, row counts, and schema for *ml_dir*."""
    ml_path = Path(ml_dir)
    manifest_path = ml_path / "ml_manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(f"ML manifest not found: {manifest_path}")

    df = pd.read_parquet(manifest_path)
    family_stats: Dict[str, int] = (
        df["scenario_family"].value_counts().to_dict()
        if "scenario_family" in df.columns
        else {}
    )
    id_to_family: Dict[str, str] = (
        dict(zip(df["scenario_id"], df["scenario_family"]))
        if {"scenario_id", "scenario_family"}.issubset(df.columns)
        else {}
    )

    window_files = sorted(ml_path.glob("*/windows/*.parquet"))

    window_count_by_family: Dict[str, int] = {}
    window_count_by_split: Dict[str, int] = {}
    row_count_by_family: Dict[str, int] = {}
    row_count_by_split: Dict[str, int] = {}
    total_windows = 0
    total_rows = 0
    window_schema: Optional[List[Tuple[str, str]]] = None

    for w_file in window_files:
        split = w_file.parent.parent.name
        fname = w_file.name
        if fname.endswith("_windows.parquet"):
            scenario_id = fname[: -len("_windows.parquet")]
        else:
            scenario_id = w_file.stem

        family = id_to_family.get(scenario_id, "unknown")

        wdf = pd.read_parquet(w_file)
        n_rows = int(len(wdf))
        n_windows = (
            int(wdf["window_id"].nunique())
            if "window_id" in wdf.columns
            else n_rows
        )

        total_windows += n_windows
        total_rows += n_rows
        window_count_by_family[family] = window_count_by_family.get(family, 0) + n_windows
        window_count_by_split[split] = window_count_by_split.get(split, 0) + n_windows
        row_count_by_family[family] = row_count_by_family.get(family, 0) + n_rows
        row_count_by_split[split] = row_count_by_split.get(split, 0) + n_rows

        if window_schema is None:
            window_schema = [(col, str(dtype)) for col, dtype in wdf.dtypes.items()]

    return {
        "ml_dir": str(ml_path),
        "manifest_families": family_stats,
        "total_windows": total_windows,
        "total_rows": total_rows,
        "windows_by_family": window_count_by_family,
        "windows_by_split": window_count_by_split,
        "rows_by_family": row_count_by_family,
        "rows_by_split": row_count_by_split,
        "window_schema": window_schema,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect scenario family and sliding-window statistics for a Phase 2 ML dataset."
    )
    parser.add_argument(
        "--ml-dir",
        type=str,
        default="dataset_output_ml",
        help="Path to Phase 2 ML dataset directory containing ml_manifest.parquet (default: dataset_output_ml)",
    )
    args = parser.parse_args(argv)

    ml_path = Path(args.ml_dir)
    manifest_path = ml_path / "ml_manifest.parquet"
    if not manifest_path.exists():
        print(
            f"ML dataset not found at '{ml_path}' (missing '{manifest_path}'). "
            "Run Phase 2 preparation first or pass --ml-dir <path>."
        )
        return 0

    stats = compute_ml_stats(ml_path)

    print("\n--- Family Stats ---")
    print(stats["manifest_families"])

    print("\n--- Window Stats ---")
    print("Total windows (unique window_id):", stats["total_windows"])
    print("Total rows:", stats["total_rows"])
    print("Windows by family:", stats["windows_by_family"])
    print("Windows by split:", stats["windows_by_split"])
    print("Rows by family:", stats["rows_by_family"])
    print("Rows by split:", stats["rows_by_split"])

    print("\n--- Window Schema ---")
    if stats["window_schema"]:
        for col, dtype in stats["window_schema"]:
            print(f"- {col}: {dtype}")
    else:
        print("No schema found.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

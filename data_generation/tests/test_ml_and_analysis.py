"""
Comprehensive unit and integration tests for Phase-2 ML dataset preparation,
sliding-window extraction, derived labels, coverage analytics, QA analysis,
and ML window/family statistics (`extract_stats.py`).

All fixtures are generated synthetically inside pytest's `tmp_path` so no
tracked files or repository state are mutated.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_generation.analysis.qa_analysis import CheckResult, run_qa
from data_generation.config import (
    MLPrepConfig,
    SplittingConfig,
    WindowsConfig,
    load_ml_prep_config,
)
from data_generation.ml_prep.coverage import (
    compute_coverage_report,
    save_coverage_report,
)
from data_generation.ml_prep.derived_labels import (
    compute_critical_pressure_time,
    compute_linepack_recovery_time,
)
from data_generation.ml_prep.ml_prep import (
    assign_splits,
    compute_all_derived_labels,
    compute_and_save_normalization,
    compute_derived_features,
    run_prepare_ml,
)
from data_generation.ml_prep.windows import (
    MLWindow,
    generate_windows,
    save_windows,
)
from data_generation.simulation.manifest import ManifestManager

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_PREP_YAML = REPO_ROOT / "data_generation" / "configs" / "ml_prep.yaml"


def _load_extract_stats_module():
    import importlib.util

    for candidate in (
        REPO_ROOT / "archive" / "legacy_scripts" / "extract_stats.py",
        REPO_ROOT / "extract_stats.py",
    ):
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("extract_stats", candidate)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("extract_stats.py not found in archive/legacy_scripts/ or repo root")


_extract_stats_mod = _load_extract_stats_module()
compute_ml_stats = _extract_stats_mod.compute_ml_stats
extract_stats_main = _extract_stats_mod.main

MANIFEST_24_COLUMNS = [
    "scenario_id",
    "seed",
    "scenario_family",
    "history_pattern",
    "generator_version",
    "simulator_version",
    "config_hash",
    "event_time",
    "simulation_end",
    "history_duration",
    "forecast_horizon",
    "status",
    "validation_status",
    "reason",
    "output_path",
    "generation_time_s",
    "timestamp",
    "hostname",
    "worker_pid",
    "initial_conditions_json",
    "pre_event_schedule_json",
    "event_schedule_json",
    "post_event_schedule_json",
    "scenario_metadata_json",
]

TRAJECTORY_11_COLUMNS = [
    "time_s",
    "inlet_pressure_Pa",
    "inlet_flow_kg_s",
    "inlet_temperature_K",
    "outlet_pressure_Pa",
    "outlet_flow_kg_s",
    "outlet_temperature_K",
    "linepack_kg",
    "roughness_multiplier",
    "kc_multiplier",
    "inlet_drift_kg_s",
]

EXPECTED_22_WINDOW_COLUMNS = {
    "time_s",
    "inlet_pressure_Pa",
    "inlet_flow_kg_s",
    "inlet_temperature_K",
    "outlet_pressure_Pa",
    "outlet_flow_kg_s",
    "outlet_temperature_K",
    "linepack_kg",
    "net_boundary_flow_kg_s",
    "delta_inlet_pressure_Pa",
    "delta_outlet_pressure_Pa",
    "window_id",
    "scenario_id",
    "window_t_start",
    "mode",
    "window_class",
    "cond_roughness_multiplier",
    "cond_kc_multiplier",
    "cond_inlet_drift_kg_s",
    "p0_inlet_pressure_Pa",
    "p0_outlet_pressure_Pa",
    "partition",
}


def _make_trajectory_df(
    kind: str,
    duration_s: float = 28800.0,
    dt_s: float = 60.0,
    roughness_mult: float = 1.0,
    kc_mult: float = 1.0,
    inlet_drift: float = 0.0,
    p_offset_Pa: float = 0.0,
) -> pd.DataFrame:
    """
    Construct a physically consistent 11-column trajectory DataFrame:
    - Strictly steady warmup over [0, 1800] s so QA steady-state checks pass.
    - Exact trapezoidal mass conservation (d_linepack == integral(Q_in - Q_out) dt).
    - Smooth per-step pressure changes (< 5 bar/step) within [1, 10] MPa.
    """
    times = np.arange(0.0, duration_s + dt_s, dt_s, dtype=float)
    n = len(times)

    q_in = np.full(n, 140.0, dtype=float)
    q_out = np.full(n, 140.0, dtype=float)
    p_in = np.full(n, 7_000_000.0 + p_offset_Pa, dtype=float)
    p_out = np.full(n, 6_400_000.0 + p_offset_Pa, dtype=float)
    t_in = np.full(n, 300.0, dtype=float)
    t_out = np.full(n, 291.0, dtype=float)

    warmup_mask = times > 1800.0

    if kind == "steady":
        # Small gentle drift after warmup so trajectory remains steady/near-steady
        pass

    elif kind == "mild_ramp":
        # Smooth flow and pressure ramp (+10 kg/s, +180 kPa) after warmup
        ramp = np.clip((times - 2400.0) / 7200.0, 0.0, 1.0)
        q_in = 140.0 + 10.0 * ramp
        q_out = 140.0 + 8.0 * np.clip((times - 3600.0) / 7200.0, 0.0, 1.0)
        p_in = (7_000_000.0 + p_offset_Pa) + 180_000.0 * ramp
        p_out = (6_400_000.0 + p_offset_Pa) + 120_000.0 * ramp

    elif kind == "heavy_ramp":
        # Large transient ramp (+35 kg/s, +600 kPa)
        ramp = np.clip((times - 2400.0) / 5400.0, 0.0, 1.0)
        q_in = 140.0 + 35.0 * ramp
        q_out = 140.0 + 10.0 * ramp
        p_in = (7_000_000.0 + p_offset_Pa) + 600_000.0 * ramp
        p_out = (6_400_000.0 + p_offset_Pa) + 450_000.0 * ramp

    elif kind == "trip_crossing":
        # Outlet pressure smoothly drops from 6.4 MPa below 40 barg (4,101,325 Pa) to 3.8 MPa
        # Rate: 2.6 MPa over 14,400 s = ~10.8 kPa per 60 s step (well below 500 kPa jump limit)
        drop_frac = np.clip((times - 2400.0) / 14400.0, 0.0, 1.0)
        q_in = 140.0 - 50.0 * drop_frac
        q_out = 140.0 + 25.0 * drop_frac
        p_in = (7_000_000.0 + p_offset_Pa) - 2_200_000.0 * drop_frac
        p_out = (6_400_000.0 + p_offset_Pa) - 2_600_000.0 * drop_frac

    elif kind == "depletion_recovery":
        # Nominal target linepack is 28,300,115.6 kg -> 95% threshold is 26,885,109.82 kg.
        # Start at 28.5e6 kg; deplete by ~2.16e6 kg over [2400, 13200] s (net -200 kg/s),
        # then recharge by ~2.40e6 kg over [13200, 25200] s (net +200 kg/s).
        dep_mask = (times > 2400.0) & (times <= 13200.0)
        rec_mask = (times > 13200.0) & (times <= 25200.0)
        q_in[dep_mask] = 50.0
        q_out[dep_mask] = 250.0  # net -200 kg/s * 10800 s = -2.16e6 kg -> lp hits ~26.34e6 kg
        q_in[rec_mask] = 260.0
        q_out[rec_mask] = 60.0   # net +200 kg/s * 12000 s = +2.40e6 kg -> lp recovers > 28.7e6 kg

        # Smooth sinusoidal pressure swing consistent with depletion & recharge
        phase = np.zeros(n)
        active = warmup_mask
        phase[active] = np.sin(2.0 * np.pi * (times[active] - 1800.0) / 24000.0)
        p_in = (7_000_000.0 + p_offset_Pa) - 500_000.0 * np.maximum(0.0, -phase) + 300_000.0 * np.maximum(0.0, phase)
        p_out = (6_400_000.0 + p_offset_Pa) - 600_000.0 * np.maximum(0.0, -phase) + 250_000.0 * np.maximum(0.0, phase)

    else:
        raise ValueError(f"Unknown synthetic trajectory kind: {kind}")

    # Integrate exact trapezoidal linepack so mass balance residual is ~0
    net_flow = q_in - q_out
    dt_arr = np.diff(times)
    lp = np.empty(n, dtype=float)
    lp[0] = 28_500_000.0
    lp[1:] = lp[0] + np.cumsum(0.5 * (net_flow[:-1] + net_flow[1:]) * dt_arr)

    df = pd.DataFrame(
        {
            "time_s": times,
            "inlet_pressure_Pa": p_in,
            "inlet_flow_kg_s": q_in,
            "inlet_temperature_K": t_in,
            "outlet_pressure_Pa": p_out,
            "outlet_flow_kg_s": q_out,
            "outlet_temperature_K": t_out,
            "linepack_kg": lp,
            "roughness_multiplier": np.full(n, roughness_mult, dtype=float),
            "kc_multiplier": np.full(n, kc_mult, dtype=float),
            "inlet_drift_kg_s": np.full(n, inlet_drift, dtype=float),
        }
    )
    assert list(df.columns) == TRAJECTORY_11_COLUMNS
    return df


@pytest.fixture(scope="module")
def synthetic_phase1_and_ml(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path]:
    """
    Build a clean synthetic Phase-1 dataset once per module in `tmp_path_factory` with:
    - 6 ACCEPTED scenarios across 3 families (ensuring train/validation/test coverage)
      plus 1 REJECTED record to verify status filtering and QA rejection reporting.
    - Valid 24-column `manifest.parquet` and 11-column `trajectories/*.parquet`.
    - Scenarios covering steady operation, mild/heavy transient ramps, pressure trip
      crossing (< 40 barg), and linepack depletion + recovery.
    Also runs Phase-2 `run_prepare_ml` once into `ml_ready` for fast verification.
    """
    base_tmp = tmp_path_factory.mktemp("ml_and_qa_suite")
    raw_dir = base_tmp / "phase1_raw"
    ml_ready = base_tmp / "ml_ready"
    traj_dir = raw_dir / "trajectories"
    meta_dir = raw_dir / "metadata"
    traj_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        # (scenario_id, seed, family, history_pattern, kind, drift)
        ("S000001_stable", 101, "steady_operation", "steady", "steady", 0.0),
        ("S000002", 102, "steady_operation", "cyclic", "mild_ramp", 0.5),
        ("S000003", 103, "demand_surge", "steady", "heavy_ramp", -0.25),
        ("S000004", 104, "demand_surge", "ramping", "trip_crossing", 0.0),
        ("S000005", 105, "inlet_shutdown", "steady", "depletion_recovery", 0.2),
        ("S000006", 106, "inlet_shutdown", "ramping", "heavy_ramp", 0.0),
    ]

    records: List[Dict[str, object]] = []
    for idx, (sid, seed, family, hist_pat, kind, drift) in enumerate(specs):
        df = _make_trajectory_df(
            kind=kind,
            duration_s=28800.0,
            dt_s=60.0,
            roughness_mult=1.0 + 0.02 * idx,
            kc_mult=1.0 - 0.01 * idx,
            inlet_drift=drift,
            p_offset_Pa=10_000.0 * idx,
        )
        rel_path = f"trajectories/{sid}.parquet"
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, raw_dir / rel_path)

        records.append(
            {
                "scenario_id": sid,
                "seed": seed,
                "scenario_family": family,
                "history_pattern": hist_pat,
                "generator_version": "1.0.0",
                "simulator_version": "PipeTwin_1.0",
                "config_hash": "deadbeef12345678",
                "event_time": 3600.0,
                "simulation_end": 28800.0,
                "history_duration": 3600.0,
                "forecast_horizon": 25200.0,
                "status": "ACCEPTED",
                "validation_status": "PASS",
                "reason": "OK",
                "output_path": rel_path,
                "generation_time_s": 1.25,
                "timestamp": "2026-11-30T12:00:00",
                "hostname": "pytest-node",
                "worker_pid": 12345,
                "initial_conditions_json": json.dumps({"p_inlet": 7e6, "p_outlet": 6.4e6}),
                "pre_event_schedule_json": json.dumps([]),
                "event_schedule_json": json.dumps({"family": family}),
                "post_event_schedule_json": json.dumps([]),
                "scenario_metadata_json": json.dumps({"kind": kind}),
            }
        )

    # Add 1 REJECTED record to verify ACCEPTED filtering and rejection accounting
    records.append(
        {
            "scenario_id": "S000007_rej",
            "seed": 107,
            "scenario_family": "demand_surge",
            "history_pattern": "steady",
            "generator_version": "1.0.0",
            "simulator_version": "PipeTwin_1.0",
            "config_hash": "deadbeef12345678",
            "event_time": 3600.0,
            "simulation_end": 28800.0,
            "history_duration": 3600.0,
            "forecast_horizon": 25200.0,
            "status": "REJECTED",
            "validation_status": "FAIL",
            "reason": "pressure_bounds_violation",
            "output_path": "rejected/trajectories/S000007_rej.parquet",
            "generation_time_s": 0.4,
            "timestamp": "2026-11-30T12:01:00",
            "hostname": "pytest-node",
            "worker_pid": 12345,
            "initial_conditions_json": json.dumps({}),
            "pre_event_schedule_json": json.dumps([]),
            "event_schedule_json": json.dumps({}),
            "post_event_schedule_json": json.dumps([]),
            "scenario_metadata_json": json.dumps({}),
        }
    )

    manifest_df = pd.DataFrame(records, columns=MANIFEST_24_COLUMNS)
    assert list(manifest_df.columns) == MANIFEST_24_COLUMNS
    assert len(manifest_df.columns) == 24
    manifest_df.to_parquet(raw_dir / "manifest.parquet", index=False)

    with open(meta_dir / "generation_config.json", "w") as f:
        json.dump({"seed": 42, "synthetic_fixture": True}, f)

    cfg = load_ml_prep_config(ML_PREP_YAML)
    cfg.windows = WindowsConfig(
        history_length_minutes=30.0,
        forecast_horizon_minutes=120.0,
        stride_minutes=60.0,
        ml_sampling_dt_seconds=60.0,
    )
    run_prepare_ml(raw_dir, ml_ready, cfg, seed=42)
    return raw_dir, ml_ready


# ==============================================================================
# 1. ml_prep/ml_prep.py: Splits, Train-Only Normalization & End-to-End Pipeline
# ==============================================================================


def test_assign_splits_stratification_and_determinism():
    """Verify deterministic seeding and proportional per-family split stratification."""
    rows = []
    for fam_idx, fam in enumerate(["demand_surge", "inlet_shutdown", "steady_operation"]):
        for k in range(4):
            rows.append(
                {
                    "scenario_id": f"S_{fam_idx}_{k}",
                    "scenario_family": fam,
                    "history_pattern": "steady",
                }
            )
    manifest_df = pd.DataFrame(rows)
    split_cfg = SplittingConfig(train=0.7, validation=0.15, test=0.15)

    splits_a = assign_splits(manifest_df, split_cfg, seed=123)
    splits_b = assign_splits(manifest_df, split_cfg, seed=123)
    splits_diff_seed = assign_splits(manifest_df, split_cfg, seed=999)

    # Exact determinism for identical seed
    pd.testing.assert_frame_equal(splits_a, splits_b)
    assert set(splits_a["scenario_id"]) == set(manifest_df["scenario_id"])
    assert set(splits_a["split"]) == {"train", "validation", "test"}

    # Different seed changes permutation while keeping identical per-family counts
    assert not splits_a.equals(splits_diff_seed)

    # Each 4-member family must place >=1 scenario into train, validation, and test
    merged = manifest_df.merge(splits_a, on="scenario_id")
    for fam, grp in merged.groupby("scenario_family"):
        counts = grp["split"].value_counts().to_dict()
        assert counts.get("train", 0) == 2, f"{fam} train count mismatch: {counts}"
        assert counts.get("validation", 0) == 1, f"{fam} val count mismatch: {counts}"
        assert counts.get("test", 0) == 1, f"{fam} test count mismatch: {counts}"


def test_compute_normalization_stats_train_only_zero_leakage(tmp_path: Path):
    """
    Verify `compute_and_save_normalization` writes the expected `normalization.json`
    schema, applies `inlet_drift_kg_s` overlay + `net_boundary_flow_kg_s`, and
    exhibits ZERO data leakage from validation or test trajectories.
    """
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    (src_dir / "trajectories").mkdir(parents=True)

    # Train trajectories: P_in strictly in [6.8e6, 7.0e6], T_in = 300 K, drift = +2.0 kg/s
    df_train_1 = _make_trajectory_df("steady", duration_s=3600.0, dt_s=60.0, inlet_drift=2.0)
    df_train_1["inlet_pressure_Pa"] = 6_800_000.0
    df_train_2 = _make_trajectory_df("steady", duration_s=3600.0, dt_s=60.0, inlet_drift=2.0)
    df_train_2["inlet_pressure_Pa"] = 7_000_000.0

    # Validation & Test trajectories: extreme sentinel values that MUST NOT leak
    df_val = _make_trajectory_df("steady", duration_s=3600.0, dt_s=60.0, inlet_drift=50.0)
    df_val["inlet_pressure_Pa"] = 9_900_000.0
    df_val["inlet_temperature_K"] = 395.0

    df_test = _make_trajectory_df("steady", duration_s=3600.0, dt_s=60.0, inlet_drift=-40.0)
    df_test["inlet_pressure_Pa"] = 1_500_000.0
    df_test["inlet_temperature_K"] = 210.0

    df_train_1.to_parquet(src_dir / "trajectories" / "S_tr1.parquet", index=False)
    df_train_2.to_parquet(src_dir / "trajectories" / "S_tr2.parquet", index=False)
    df_val.to_parquet(src_dir / "trajectories" / "S_val.parquet", index=False)
    df_test.to_parquet(src_dir / "trajectories" / "S_tst.parquet", index=False)

    split_assignments = pd.DataFrame(
        {
            "scenario_id": ["S_tr1", "S_tr2", "S_val", "S_tst"],
            "split": ["train", "train", "validation", "test"],
        }
    )

    compute_and_save_normalization(out_dir, split_assignments, src_dir)

    norm_path = out_dir / "metadata" / "normalization.json"
    assert norm_path.exists()
    with open(norm_path, "r") as f:
        stats = json.load(f)

    # Time columns excluded; all 11 non-time numeric features (incl. derived net flow) present
    assert "time_s" not in stats
    expected_norm_cols = set(TRAJECTORY_11_COLUMNS) - {"time_s"} | {"net_boundary_flow_kg_s"}
    assert set(stats.keys()) == expected_norm_cols

    for col, col_stats in stats.items():
        assert set(col_stats.keys()) == {"mean", "std", "min", "max", "p05", "p95"}, col

    # Zero leakage assertions: min/max/mean reflect ONLY S_tr1 & S_tr2
    assert stats["inlet_pressure_Pa"]["min"] == pytest.approx(6_800_000.0)
    assert stats["inlet_pressure_Pa"]["max"] == pytest.approx(7_000_000.0)
    assert stats["inlet_pressure_Pa"]["mean"] == pytest.approx(6_900_000.0)
    assert stats["inlet_temperature_K"]["min"] == pytest.approx(300.0)
    assert stats["inlet_temperature_K"]["max"] == pytest.approx(300.0)

    # Verify sensor drift overlay (+2.0 kg/s on base 140.0 kg/s -> 142.0 kg/s, net = +2.0 kg/s)
    assert stats["inlet_flow_kg_s"]["mean"] == pytest.approx(142.0)
    assert stats["net_boundary_flow_kg_s"]["mean"] == pytest.approx(2.0)


def test_prepare_ml_end_to_end_and_extract_stats(
    synthetic_phase1_and_ml: Tuple[Path, Path],
):
    """
    Verify full Phase-2 `run_prepare_ml` output in `ml_ready`:
    - 27-col `ml_manifest.parquet` (6 ACCEPTED scenarios, REJECTED filtered out)
    - `metadata/normalization.json`
    - `train|validation|test/{trajectories,windows}/` structure & 22-col windows
    - `coverage.py` report generation & serialization on `ml_manifest.parquet`
    - `extract_stats.py` (`compute_ml_stats` & CLI `main`) family stripping `_windows.parquet`
    """
    _, ml_ready = synthetic_phase1_and_ml

    # 1. Verify 27-col ml_manifest.parquet
    ml_manifest_path = ml_ready / "ml_manifest.parquet"
    assert ml_manifest_path.exists()
    ml_df = pd.read_parquet(ml_manifest_path)
    assert len(ml_df) == 6  # S000007_rej excluded
    assert len(ml_df.columns) == 27
    assert set(ml_df.columns) == set(MANIFEST_24_COLUMNS) | {
        "split",
        "critical_pressure_time_s",
        "linepack_recovery_time_s",
    }
    assert set(ml_df["split"]) == {"train", "validation", "test"}

    # Check derived label values inside ml_manifest.parquet
    by_id = ml_df.set_index("scenario_id")
    assert pd.notna(by_id.loc["S000004", "critical_pressure_time_s"])
    assert pd.isna(by_id.loc["S000001_stable", "critical_pressure_time_s"])
    assert pd.notna(by_id.loc["S000005", "linepack_recovery_time_s"])
    assert pd.isna(by_id.loc["S000001_stable", "linepack_recovery_time_s"])

    # 2. Verify normalization.json exists
    norm_file = ml_ready / "metadata" / "normalization.json"
    assert norm_file.exists()

    # 3. Verify split directories, trajectory symlinks/copies, and 22-col window files
    total_traj_links = 0
    total_win_files = 0
    for split in ("train", "validation", "test"):
        traj_split_dir = ml_ready / split / "trajectories"
        win_split_dir = ml_ready / split / "windows"
        assert traj_split_dir.is_dir()
        assert win_split_dir.is_dir()

        t_files = list(traj_split_dir.glob("*.parquet"))
        w_files = list(win_split_dir.glob("*_windows.parquet"))
        assert len(t_files) >= 1
        assert len(w_files) >= 1
        total_traj_links += len(t_files)
        total_win_files += len(w_files)

        sample_wdf = pd.read_parquet(w_files[0])
        assert len(sample_wdf.columns) == 22
        assert set(sample_wdf.columns) == EXPECTED_22_WINDOW_COLUMNS

    assert total_traj_links == 6
    assert total_win_files == 6

    # 4. Verify coverage.py (`compute_coverage_report` & `save_coverage_report`) on ml_manifest
    mgr = ManifestManager(ml_ready)
    mgr.manifest_path = ml_manifest_path
    cov_report = compute_coverage_report(mgr)
    assert cov_report["total_cases"] == 6
    assert cov_report["accepted_cases"] == 6
    assert cov_report["status_counts"] == {"ACCEPTED": 6}
    assert sum(cov_report["family_distribution"].values()) == pytest.approx(1.0)
    assert sum(cov_report["history_distribution"].values()) == pytest.approx(1.0)
    assert sum(cov_report["split_distribution"].values()) == 6
    assert "distributions" in cov_report
    assert "inlet_pressure_Pa" in cov_report["distributions"]

    cov_path = ml_ready / "metadata" / "coverage.json"
    save_coverage_report(cov_report, cov_path)
    assert cov_path.exists()
    with open(cov_path, "r") as f:
        saved_cov = json.load(f)
    assert saved_cov["accepted_cases"] == 6

    # 5. Verify extract_stats.py (`compute_ml_stats` & CLI) strips `_windows.parquet` properly
    ml_stats = compute_ml_stats(ml_ready)
    assert ml_stats["manifest_families"] == {
        "steady_operation": 2,
        "demand_surge": 2,
        "inlet_shutdown": 2,
    }
    assert "unknown" not in ml_stats["windows_by_family"]
    assert set(ml_stats["windows_by_family"].keys()) == {
        "steady_operation",
        "demand_surge",
        "inlet_shutdown",
    }
    assert ml_stats["total_windows"] > 0
    # Each window has 31 history + 120 future_prescribed_inputs + 120 future_responses = 271 rows
    assert ml_stats["total_rows"] == ml_stats["total_windows"] * (31 + 120 + 120)
    assert sum(ml_stats["windows_by_family"].values()) == ml_stats["total_windows"]
    assert sum(ml_stats["windows_by_split"].values()) == ml_stats["total_windows"]
    assert len(ml_stats["window_schema"]) == 22

    # Also test `extract_stats.main` CLI entry point (both valid dir and missing dir)
    rc_ok = extract_stats_main(["--ml-dir", str(ml_ready)])
    assert rc_ok == 0
    rc_missing = extract_stats_main(["--ml-dir", str(ml_ready / "nonexistent_dir")])
    assert rc_missing == 0


# ==============================================================================
# 2. ml_prep/windows.py: Causal Resampling, P0/Delta-P, Schema & Downsampling
# ==============================================================================


def test_windows_causal_backward_resampling_and_delta_p_grounding(tmp_path: Path):
    """
    Verify strictly causal backward resampling (`merge_asof(..., direction='backward')`),
    exact `p0` anchor extraction at `t = t_start`, `delta_inlet_pressure_Pa` /
    `delta_outlet_pressure_Pa` computation, interior spatial sensor stripping, and
    the 22-column 3-partition Parquet layout.
    """
    # Irregular solver timestamps: step jump occurs at t = 61 s (just AFTER grid point t = 60 s)
    irregular_times = np.array(
        [0.0, 19.0, 61.0, 120.0, 180.0, 240.0, 300.0, 360.0], dtype=float
    )
    p_in = np.array(
        [7.00e6, 7.01e6, 7.50e6, 7.55e6, 7.60e6, 7.65e6, 7.70e6, 7.75e6], dtype=float
    )
    p_out = np.array(
        [6.40e6, 6.41e6, 6.10e6, 6.05e6, 6.00e6, 5.95e6, 5.90e6, 5.85e6], dtype=float
    )
    n = len(irregular_times)

    raw_df = pd.DataFrame(
        {
            "time_s": irregular_times,
            "inlet_pressure_Pa": p_in,
            "inlet_flow_kg_s": np.linspace(140.0, 165.0, n),
            "inlet_temperature_K": np.full(n, 300.0),
            "outlet_pressure_Pa": p_out,
            "outlet_flow_kg_s": np.full(n, 140.0),
            "outlet_temperature_K": np.full(n, 290.0),
            "linepack_kg": np.full(n, 28_500_000.0),
            "roughness_multiplier": np.full(n, 1.05),
            "kc_multiplier": np.full(n, 0.98),
            "inlet_drift_kg_s": np.full(n, 0.3),
            # Include interior spatial columns to verify leakage-prevention stripping
            "F_seg_0": np.full(n, 140.0),
            "T_node_1": np.full(n, 295.0),
        }
    )
    df = compute_derived_features(raw_df)

    # 2 min history (120 s), 3 min horizon (180 s), 1 min stride (60 s), dt = 60 s
    win_cfg = WindowsConfig(
        history_length_minutes=2.0,
        forecast_horizon_minutes=3.0,
        stride_minutes=1.0,
        ml_sampling_dt_seconds=60.0,
    )
    windows = generate_windows(df, "S_causal_stable", win_cfg, seed=7)
    assert len(windows) == 2  # t_start = 120.0 and t_start = 180.0

    w0 = windows[0]
    assert w0.t_start == pytest.approx(120.0)
    # History covers [-120, -60, 0] -> corresponding to absolute [0, 60, 120] s
    assert list(w0.history_df["time_s"]) == [-120.0, -60.0, 0.0]
    # Target covers [+60, +120, +180] -> corresponding to absolute [180, 240, 300] s
    assert list(w0.target_df["time_s"]) == [60.0, 120.0, 180.0]

    # Causal check at absolute t = 60 s (relative -60 s): MUST take t = 19 s value (7.01e6),
    # NEVER peeking ahead at t = 61 s (7.50e6)!
    p_at_rel_minus_60 = w0.history_df.loc[
        w0.history_df["time_s"] == -60.0, "inlet_pressure_Pa"
    ].iloc[0]
    assert p_at_rel_minus_60 == pytest.approx(7.01e6)

    # Anchor P0 at t = 120 s (relative 0.0 s) equals 7.55e6 and 6.05e6
    assert w0.p0_anchors["inlet_pressure_Pa"] == pytest.approx(7.55e6)
    assert w0.p0_anchors["outlet_pressure_Pa"] == pytest.approx(6.05e6)

    # Delta-P targets at [180, 240, 300] s: [7.60e6, 7.65e6, 7.70e6] - 7.55e6 = [+50k, +100k, +150k]
    np.testing.assert_allclose(
        w0.target_df["delta_inlet_pressure_Pa"].values,
        [50_000.0, 100_000.0, 150_000.0],
    )
    np.testing.assert_allclose(
        w0.target_df["delta_outlet_pressure_Pa"].values,
        [-50_000.0, -100_000.0, -150_000.0],
    )
    assert "inlet_pressure_Pa" not in w0.target_df.columns
    assert "outlet_pressure_Pa" not in w0.target_df.columns

    # Interior F_seg_* and T_node_* stripped from both history and target
    assert "F_seg_0" not in w0.history_df.columns
    assert "T_node_1" not in w0.history_df.columns
    assert "F_seg_0" not in w0.target_df.columns
    assert "T_node_1" not in w0.target_df.columns

    # Save to Parquet and verify 22-col boundary window schema and 3 partitions
    out_parquet = tmp_path / "S_causal_windows.parquet"
    save_windows(windows, str(out_parquet))
    wdf = pd.read_parquet(out_parquet)
    assert len(wdf.columns) == 22
    assert set(wdf.columns) == EXPECTED_22_WINDOW_COLUMNS

    partitions = set(wdf["partition"].unique())
    assert partitions == {"history", "future_prescribed_inputs", "future_responses"}

    hist_rows = wdf[wdf["partition"] == "history"]
    ctrl_rows = wdf[wdf["partition"] == "future_prescribed_inputs"]
    resp_rows = wdf[wdf["partition"] == "future_responses"]

    # Past context: absolute pressures populated, delta pressures null
    assert hist_rows["inlet_pressure_Pa"].notna().all()
    assert hist_rows["delta_inlet_pressure_Pa"].isna().all()
    # Future controls: prescribed flows & temperatures populated, delta pressures null
    assert ctrl_rows[["inlet_flow_kg_s", "outlet_flow_kg_s", "inlet_temperature_K", "outlet_temperature_K"]].notna().all().all()
    assert ctrl_rows["delta_inlet_pressure_Pa"].isna().all()
    assert ctrl_rows["linepack_kg"].isna().all()
    # Future responses: delta pressures & linepack populated, prescribed flows null
    assert resp_rows[["delta_inlet_pressure_Pa", "delta_outlet_pressure_Pa", "linepack_kg"]].notna().all().all()
    assert resp_rows["inlet_flow_kg_s"].isna().all()


def test_windows_regime_classification_and_steady_state_downsampling():
    """
    Verify `steady_state`, `mild_transient`, and `heavy_transient` classification
    thresholds and probabilistic downsampling of `steady_state` windows on non-stable IDs.
    """
    win_cfg = WindowsConfig(
        history_length_minutes=10.0,
        forecast_horizon_minutes=20.0,
        stride_minutes=15.0,
        ml_sampling_dt_seconds=60.0,
    )

    # 1. Steady-state trajectory (0 Pa pressure swing, 0 kg/s flow swing) over 5 hours -> 19 candidate windows
    steady_df = compute_derived_features(
        _make_trajectory_df("steady", duration_s=18000.0, dt_s=60.0)
    )
    # Stable scenario ID keeps 100% of steady-state windows
    kept_stable = generate_windows(steady_df, "S000100_stable", win_cfg, seed=42)
    # Non-stable scenario ID downsamples steady-state windows (~5% kept)
    kept_downsampled = generate_windows(steady_df, "S000100", win_cfg, seed=42)

    assert len(kept_stable) == 19
    assert all(w.window_class == "steady_state" for w in kept_stable)
    assert len(kept_downsampled) < 6  # ~5% of 19 is ~1 window

    # 2. Mild transient: 100 kPa swing in [50 kPa, 300 kPa] and flow swing <= 15 kg/s
    mild_df = steady_df.copy()
    mild_df["inlet_pressure_Pa"] = 7_000_000.0 + 100_000.0 * (mild_df["time_s"] / 1200.0)
    mild_windows = generate_windows(mild_df, "S_mild", win_cfg, seed=42)
    assert len(mild_windows) == 19
    assert all(w.window_class == "mild_transient" for w in mild_windows)

    # 3. Heavy transient: > 300 kPa swing in a 20-min window (e.g., 450 kPa per 1200 s)
    heavy_df = steady_df.copy()
    heavy_df["inlet_pressure_Pa"] = 7_000_000.0 + 450_000.0 * (heavy_df["time_s"] / 1200.0)
    heavy_windows = generate_windows(heavy_df, "S_heavy", win_cfg, seed=42)
    assert len(heavy_windows) == 19
    assert all(w.window_class == "heavy_transient" for w in heavy_windows)


# ==============================================================================
# 3. ml_prep/derived_labels.py: Critical Pressure & Linepack Recovery Labels
# ==============================================================================


def test_derived_labels_threshold_and_recovery(
    synthetic_phase1_and_ml: Tuple[Path, Path],
):
    """Verify `compute_critical_pressure_time`, `compute_linepack_recovery_time`, and batch wrapper."""
    synthetic_phase1_dir, _ = synthetic_phase1_and_ml
    # Direct unit checks on controlled trajectories
    times = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    threshold_pa = 40.0 * 1e5 + 101325.0  # 4,101,325.0 Pa

    df_trip = pd.DataFrame(
        {
            "time_s": times,
            "outlet_pressure_Pa": [5.0e6, 4.5e6, 4.101325e6, 4.05e6, 3.9e6, 3.8e6],
            "linepack_kg": [28.5e6, 27.0e6, 26.5e6, 26.7e6, 27.0e6, 27.5e6],
        }
    )
    # Strictly `< threshold_Pa`: 4,101,325.0 at t=120 is not `<`, so first `<` is at t=180.0
    assert compute_critical_pressure_time(df_trip, threshold_Pa=threshold_pa) == pytest.approx(180.0)

    # Nominal = 28.0e6 -> 95% target = 26.6e6: drops below at t=120 (26.5e6), recovers >= 26.6e6 at t=180 (26.7e6)
    assert compute_linepack_recovery_time(
        df_trip, nominal_target_linepack_kg=28.0e6, recovery_criterion=0.95
    ) == pytest.approx(180.0)

    # Never trips / never depletes / depletes without recovery -> None
    df_healthy = pd.DataFrame(
        {
            "time_s": times,
            "outlet_pressure_Pa": np.full(6, 6.2e6),
            "linepack_kg": np.full(6, 28.5e6),
        }
    )
    assert compute_critical_pressure_time(df_healthy) is None
    assert compute_linepack_recovery_time(df_healthy, 28.0e6) is None

    df_unrecovered = pd.DataFrame(
        {
            "time_s": times,
            "outlet_pressure_Pa": np.full(6, 6.2e6),
            "linepack_kg": [28.5e6, 27.0e6, 26.0e6, 25.8e6, 25.9e6, 26.1e6],
        }
    )
    assert compute_linepack_recovery_time(df_unrecovered, 28.0e6) is None

    # Batch multiprocess computation on the synthetic Phase-1 fixture
    manifest_df = pd.read_parquet(synthetic_phase1_dir / "manifest.parquet")
    accepted_df = manifest_df[manifest_df["status"] == "ACCEPTED"]
    labels_df = compute_all_derived_labels(
        accepted_df, synthetic_phase1_dir, nominal_target_linepack_kg=28_300_115.6
    )
    assert len(labels_df) == 6
    by_sid = labels_df.set_index("scenario_id")
    assert by_sid.loc["S000004", "critical_pressure_time_s"] > 2400.0
    assert by_sid.loc["S000005", "linepack_recovery_time_s"] > 13200.0


def test_coverage_edge_cases(tmp_path: Path):
    """Verify `compute_coverage_report` handles empty manifests and rejected-only datasets."""
    empty_mgr = ManifestManager(tmp_path / "empty_ds")
    assert compute_coverage_report(empty_mgr) == {"error": "No data"}

    rej_dir = tmp_path / "rej_ds"
    rej_dir.mkdir()
    pd.DataFrame(
        [{"scenario_id": "S0", "status": "REJECTED"}],
    ).to_parquet(rej_dir / "manifest.parquet", index=False)
    rej_mgr = ManifestManager(rej_dir)
    rep = compute_coverage_report(rej_mgr)
    assert rep == {"total_cases": 1, "status_counts": {"REJECTED": 1}}


# ==============================================================================
# 4. analysis/qa_analysis.py: End-to-End QA Suite & qa_report.json
# ==============================================================================


def test_run_qa_analysis_end_to_end(
    synthetic_phase1_and_ml: Tuple[Path, Path], tmp_path: Path
):
    """
    Execute QA analysis end-to-end (both `run_qa` Python API and CLI module writing
    `qa_report.json`) and verify key `CheckResult` entries pass cleanly.
    """
    synthetic_phase1_dir, ml_ready = synthetic_phase1_and_ml
    # Populate normalization.json in Phase-1 metadata so `normalization_exists` passes
    (synthetic_phase1_dir / "metadata" / "normalization.json").write_text(
        (ml_ready / "metadata" / "normalization.json").read_text()
    )

    qa_results = run_qa(synthetic_phase1_dir)
    assert qa_results["scenario_count"] == 7
    assert qa_results["accepted"] == 6
    assert qa_results["rejected"] == 1
    assert qa_results["loaded"] == 6
    assert qa_results["status"] == "TRAINING_READY"
    assert qa_results["failures"] == []

    checks = qa_results["checks"]
    # Key structural, numerical, physical, manifest-trajectory sync, and seed duplicate checks
    for check_name in (
        "manifest_schema",
        "unique_scenario_ids",
        "file_existence",
        "schema_consistency",
        "no_nan",
        "no_inf",
        "pressure_range",
        "flow_range",
        "linepack_valid",
        "time_monotonic",
        "pressure_jumps",
        "steady_state",
        "mass_balance",
        "cross_variable",
        "no_seed_dups",
        "no_split_leakage",
        "normalization_exists",
        "window_integrity",
    ):
        assert check_name in checks, f"Missing QA check: {check_name}"
        assert checks[check_name]["passed"] is True, (
            f"QA check '{check_name}' failed: {checks[check_name]}"
        )

    # Also verify CLI writes `qa_report.json` cleanly into `tmp_path / "qa"`
    qa_out_dir = tmp_path / "qa"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_generation.analysis.qa_analysis",
            "--dataset",
            str(synthetic_phase1_dir),
            "--output",
            str(qa_out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    report_path = qa_out_dir / "qa_report.json"
    assert report_path.exists(), proc.stderr
    with open(report_path, "r") as f:
        disk_report = json.load(f)
    assert disk_report["status"] == "TRAINING_READY"
    assert disk_report["checks"]["no_nan"]["passed"] is True
    assert disk_report["checks"]["no_inf"]["passed"] is True
    assert disk_report["checks"]["pressure_range"]["passed"] is True
    assert disk_report["checks"]["file_existence"]["passed"] is True
    assert disk_report["checks"]["no_seed_dups"]["passed"] is True

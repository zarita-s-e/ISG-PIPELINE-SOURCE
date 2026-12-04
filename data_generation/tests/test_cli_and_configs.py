"""Tests for Phase-1 configuration loading, validation, and CLI entry points."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from data_generation.cli import _sample_scenarios, main
from data_generation.config import (
    MLPrepConfig,
    SimulationConfig,
    SimulatorSettings,
    VariableBounds,
    _load_yaml_with_includes,
    deep_update,
    load_ml_prep_config,
    load_simulation_config,
    validate_simulation_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_YAML_PATH = REPO_ROOT / "data_generation" / "configs" / "simulation.yaml"
ML_PREP_YAML_PATH = REPO_ROOT / "data_generation" / "configs" / "ml_prep.yaml"
LIVE_SIM_JSON_PATH = REPO_ROOT / "configs" / "simulation_config.json"

EXPECTED_EVENT_FAMILIES = {
    "inlet_shutdown",
    "inlet_reduction",
    "inlet_recovery",
    "outlet_withdrawal_change",
    "combined_disturbance",
    "maintenance_intervention",
    "no_event_control",
    "fsm_continuous",
}

EXPECTED_HISTORY_PATTERNS = {
    "stable",
    "slow_drift",
    "ramp",
    "oscillation",
    "multiple_disturbances",
    "recovery_before_event",
    "near_boundary",
}

STRIPPED_BC_KEYS = {
    "mass_flow",
    "p_inlet",
    "p_outlet",
    "T_inlet",
    "T_outlet",
    "bc_mode",
    "inlet_times_hr",
    "inlet_abs_values",
    "inlet_transition",
    "outlet_times_hr",
    "outlet_abs_values",
    "outlet_transition",
    "inlet_file",
    "outlet_file",
    "tm_file",
    "ss_file",
    "ss_matching_data",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fast_cli_configs(tmp_path: Path) -> Path:
    """Create isolated YAML + JSON configs in tmp_path for fast (<2s) 21-node CLI runs."""
    sim_json_data = json.loads(LIVE_SIM_JSON_PATH.read_text())
    sim_json_data["n_nodes"] = 21
    sim_json_data["t_end"] = 600.0
    sim_json_data["max_step"] = 30.0
    # Deliberately add nested prefixes to verify basename resolution in CLI as well
    sim_json_data["pvt_file"] = (
        "nested/custom_dir/" + Path(sim_json_data["pvt_file"]).name
    )
    sim_json_data["elevation_file"] = (
        "/arbitrary/prefix/" + Path(sim_json_data["elevation_file"]).name
    )

    fast_json_path = tmp_path / "fast_simulation_config.json"
    fast_json_path.write_text(json.dumps(sim_json_data, indent=2))

    # Copy modular YAML includes into tmp_path so relative `includes:` works natively
    configs_dir = REPO_ROOT / "data_generation" / "configs"
    for inc_name in ("envelope.yaml", "events.yaml", "validation.yaml", "windows.yaml"):
        (tmp_path / inc_name).write_text((configs_dir / inc_name).read_text())

    # Override envelope pressures so every LHS point has feasible P_in > P_out steady state
    fast_yaml = {
        "simulation_config_path": str(fast_json_path),
        "includes": [
            "envelope.yaml",
            "events.yaml",
            "validation.yaml",
            "windows.yaml",
        ],
        "class_a_ratio": 1.0,
        "steady_hold": {
            "duration_minutes": 3.0,
            "tolerances": {
                "INLET_P": 0.01,
                "INLET_Q": 0.01,
                "INLET_T": 0.01,
                "OUTLET_P": 0.01,
                "OUTLET_Q": 0.01,
                "OUTLET_T": 0.01,
                "linepack": 0.01,
            },
        },
        "envelope": {
            "inlet_pressure_Pa": {
                "nominal": 7_000_000.0,
                "min": 6_900_000.0,
                "max": 7_100_000.0,
            },
            "outlet_pressure_Pa": {
                "nominal": 6_400_000.0,
                "min": 6_300_000.0,
                "max": 6_500_000.0,
            },
        },
        "parameter_sweep": {
            "roughness_multiplier": {"nominal": 1.0, "min": 0.95, "max": 1.05},
            "kc_multiplier": {"nominal": 1.0, "min": 0.98, "max": 1.02},
            "inlet_drift_kg_s": {"nominal": 0.0, "min": 0.0, "max": 0.5},
        },
    }
    fast_yaml_path = tmp_path / "fast_simulation.yaml"
    fast_yaml_path.write_text(yaml.safe_dump(fast_yaml, sort_keys=False))
    return fast_yaml_path


# ==============================================================================
# 1. Configuration Loading & Modular `includes:` Resolution
# ==============================================================================


def test_load_simulation_config_merges_includes_and_resolves_paths():
    before_hash = _sha256(LIVE_SIM_JSON_PATH)
    cfg = load_simulation_config(SIM_YAML_PATH)
    assert _sha256(LIVE_SIM_JSON_PATH) == before_hash

    assert isinstance(cfg, SimulationConfig)
    assert isinstance(cfg.simulator, SimulatorSettings)

    # SimulatorSettings basename resolution to <repo_root>/lookup_tables and <repo_root>/data
    pvt_path = Path(cfg.simulator.pvt_file)
    elev_path = Path(cfg.simulator.elevation_file)
    assert pvt_path.parent == REPO_ROOT / "lookup_tables"
    assert elev_path.parent == REPO_ROOT / "data"
    assert pvt_path.exists()
    assert elev_path.exists()
    assert cfg.simulator.length == pytest.approx(450085.0)
    assert cfg.simulator.diameter == pytest.approx(1.2192)

    # Event family & history pattern weights from events.yaml
    assert set(cfg.events.weights.keys()) == EXPECTED_EVENT_FAMILIES
    assert sum(cfg.events.weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert set(cfg.history.patterns.keys()) == EXPECTED_HISTORY_PATTERNS
    assert sum(cfg.history.patterns.values()) == pytest.approx(1.0, abs=1e-4)
    assert len(cfg.history.duration_minutes) > 0
    assert "fsm_continuous" in cfg.events.parameters

    # Envelope bounds from envelope.yaml
    assert cfg.envelope.inlet_flow_kg_s == VariableBounds(
        nominal=114.0, min=20.0, max=140.0
    )
    assert cfg.envelope.outlet_flow_kg_s == VariableBounds(
        nominal=114.0, min=105.0, max=119.0
    )
    assert cfg.envelope.inlet_pressure_Pa.min == pytest.approx(5_000_000.0)
    assert cfg.envelope.inlet_pressure_Pa.max == pytest.approx(7_500_000.0)
    assert cfg.envelope.outlet_pressure_Pa.min == pytest.approx(4_000_000.0)
    assert cfg.envelope.outlet_pressure_Pa.max == pytest.approx(6_800_000.0)
    assert cfg.envelope.outlet_trip_pressure_barg == pytest.approx(40.0)

    # Validation thresholds from validation.yaml
    assert cfg.validation.finite_values_enabled is True
    assert cfg.validation.pressure_min_Pa == pytest.approx(1_000_000.0)
    assert cfg.validation.pressure_max_Pa == pytest.approx(10_000_000.0)
    assert set(cfg.validation.numeric_instability_thresholds.keys()) == {
        "INLET_P",
        "OUTLET_P",
        "INLET_Q",
        "OUTLET_Q",
        "LINEPACK",
    }

    # Top-level simulation.yaml overrides
    assert cfg.steady_hold.duration_minutes == pytest.approx(30.0)
    assert cfg.parameter_sweep.roughness_multiplier.min < cfg.parameter_sweep.roughness_multiplier.max


def test_yaml_includes_deep_merge_override_and_missing_include(tmp_path: Path):
    base_a = {"nested": {"a": 1, "b": 2}, "scalar": "from_a"}
    base_b = {"nested": {"b": 20, "c": 30}}
    (tmp_path / "inc_a.yaml").write_text(yaml.safe_dump(base_a))
    (tmp_path / "inc_b.yaml").write_text(yaml.safe_dump(base_b))

    root = {
        "includes": ["inc_a.yaml", "inc_b.yaml"],
        "nested": {"c": 300, "d": 400},
        "scalar": "from_root",
    }
    root_path = tmp_path / "root.yaml"
    root_path.write_text(yaml.safe_dump(root))

    merged = _load_yaml_with_includes(root_path)
    assert "includes" not in merged
    assert merged["scalar"] == "from_root"
    assert merged["nested"] == {"a": 1, "b": 20, "c": 300, "d": 400}

    # Missing include raises FileNotFoundError
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump({"includes": ["does_not_exist.yaml"]}))
    with pytest.raises(FileNotFoundError, match="Included config not found"):
        _load_yaml_with_includes(bad_path)

    # Direct deep_update check
    target = {"x": {"y": 1}}
    assert deep_update(target, {"x": {"z": 2}}) == {"x": {"y": 1, "z": 2}}


def test_basename_resolution_strips_arbitrary_directory_prefixes(tmp_path: Path):
    fast_yaml = _write_fast_cli_configs(tmp_path)
    cfg = load_simulation_config(fast_yaml)

    assert Path(cfg.simulator.pvt_file).parent == REPO_ROOT / "lookup_tables"
    assert Path(cfg.simulator.elevation_file).parent == REPO_ROOT / "data"
    assert Path(cfg.simulator.pvt_file).exists()
    assert Path(cfg.simulator.elevation_file).exists()
    assert cfg.simulator.n_nodes == 21
    assert cfg.simulator.t_end == pytest.approx(600.0)


def test_load_ml_prep_config():
    ml_cfg = load_ml_prep_config(ML_PREP_YAML_PATH)
    assert isinstance(ml_cfg, MLPrepConfig)
    total_split = (
        ml_cfg.splitting.train + ml_cfg.splitting.validation + ml_cfg.splitting.test
    )
    assert total_split == pytest.approx(1.0)
    assert ml_cfg.windows.history_length_minutes > 0
    assert ml_cfg.windows.forecast_horizon_minutes > 0
    assert ml_cfg.windows.ml_sampling_dt_seconds > 0


# ==============================================================================
# 2. Configuration Validation (`validate_simulation_config`)
# ==============================================================================


def test_validate_simulation_config_accepts_valid_and_rejects_invalid():
    base_cfg = load_simulation_config(SIM_YAML_PATH)
    validate_simulation_config(base_cfg)

    # 1. History pattern weights do not sum to 1.0
    cfg = copy.deepcopy(base_cfg)
    cfg.history.patterns["slow_drift"] += 0.25
    with pytest.raises(ValueError, match="History pattern weights must sum to 1.0"):
        validate_simulation_config(cfg)

    # 2. Event family weights do not sum to 1.0
    cfg = copy.deepcopy(base_cfg)
    cfg.events.weights["fsm_continuous"] = 0.01
    with pytest.raises(ValueError, match="Event weights must sum to 1.0"):
        validate_simulation_config(cfg)

    # 3. Envelope min > max
    cfg = copy.deepcopy(base_cfg)
    cfg.envelope.inlet_pressure_Pa = VariableBounds(
        nominal=6.5e6, min=8.0e6, max=6.0e6
    )
    with pytest.raises(ValueError, match="Invalid bounds for inlet_pressure"):
        validate_simulation_config(cfg)

    # 4. Envelope nominal outside [min, max]
    cfg = copy.deepcopy(base_cfg)
    cfg.envelope.outlet_flow_kg_s = VariableBounds(
        nominal=200.0, min=105.0, max=119.0
    )
    with pytest.raises(ValueError, match="Nominal value for outlet_flow"):
        validate_simulation_config(cfg)

    # 5. Non-positive history duration
    cfg = copy.deepcopy(base_cfg)
    cfg.history.duration_minutes = [60.0, 0.0]
    with pytest.raises(ValueError, match="History durations must be positive"):
        validate_simulation_config(cfg)

    # 6. Negative event ramp duration
    cfg = copy.deepcopy(base_cfg)
    cfg.events.ramp_minutes = [30.0, -5.0]
    with pytest.raises(ValueError, match="Event ramp durations must be non-negative"):
        validate_simulation_config(cfg)

    # 7. Missing PVT lookup file
    cfg = copy.deepcopy(base_cfg)
    cfg.simulator.pvt_file = "/nonexistent/path/missing_pvt.npz"
    with pytest.raises(FileNotFoundError, match="PVT file not found"):
        validate_simulation_config(cfg)

    # 8. Missing elevation CSV file
    cfg = copy.deepcopy(base_cfg)
    cfg.simulator.elevation_file = "/nonexistent/path/missing_elev.csv"
    with pytest.raises(FileNotFoundError, match="Elevation file not found"):
        validate_simulation_config(cfg)


# ==============================================================================
# 3. CLI Subparser Help & End-to-End `generate` / `validate` / `coverage`
# ==============================================================================


@pytest.mark.parametrize(
    "sub_args,expected_token",
    [
        (["--help"], "generate"),
        (["generate", "--help"], "--n-scenarios"),
        (["prepare-ml", "--help"], "--dataset"),
        (["coverage", "--help"], "--dataset"),
        (["validate", "--help"], "--dataset"),
    ],
)
def test_cli_help_for_all_subcommands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sub_args: list[str],
    expected_token: str,
):
    monkeypatch.setattr(sys, "argv", ["data_generation", *sub_args])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert expected_token in captured.out


def test_cli_no_subcommand_prints_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(sys, "argv", ["data_generation"])
    main()
    captured = capsys.readouterr()
    assert "usage:" in captured.out.lower()


def test_cli_dry_run_and_sample_scenarios_reproducibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    before_hash = _sha256(LIVE_SIM_JSON_PATH)
    fast_yaml = _write_fast_cli_configs(tmp_path)
    dry_out = tmp_path / "dry_run_dataset"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_generation",
            "generate",
            "--config",
            str(fast_yaml),
            "--output",
            str(dry_out),
            "--n-scenarios",
            "2",
            "--seed",
            "123",
            "--dry-run",
        ],
    )
    main()
    out1 = capsys.readouterr().out
    assert "DRY RUN: Sampled 2 scenarios." in out1
    assert (dry_out / "metadata" / "generation_config.json").exists()
    assert not (dry_out / "trajectories").exists()

    # Verify deterministic scenario sampling with identical seed
    cfg = load_simulation_config(fast_yaml)
    ns = type("Args", (), {"scenario_family": None})()
    sampled = _sample_scenarios(cfg, n_scenarios=2, seed=123, args=ns)
    assert len(sampled) == 2
    assert f"{sampled[0].scenario_id}: {sampled[0].scenario_family} | {sampled[0].history_pattern}" in out1
    assert f"{sampled[1].scenario_id}: {sampled[1].scenario_family} | {sampled[1].history_pattern}" in out1
    assert _sha256(LIVE_SIM_JSON_PATH) == before_hash


def test_cli_generate_validate_and_coverage_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    before_hash = _sha256(LIVE_SIM_JSON_PATH)
    before_mtime = LIVE_SIM_JSON_PATH.stat().st_mtime_ns

    fast_yaml = _write_fast_cli_configs(tmp_path)
    out_dir = tmp_path / "e2e_phase1_out"

    # 1. Run `generate` for 1 fast 21-node scenario
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_generation",
            "generate",
            "--config",
            str(fast_yaml),
            "--output",
            str(out_dir),
            "--n-scenarios",
            "1",
            "--seed",
            "42",
            "--workers",
            "1",
            "--scenario-family",
            "no_event_control",
            "--overwrite",
        ],
    )
    main()
    capsys.readouterr()

    # Verify archived metadata stripped BC keys and recorded runtime
    gen_meta_path = out_dir / "metadata" / "generation_config.json"
    assert gen_meta_path.exists()
    gen_meta = json.loads(gen_meta_path.read_text())
    assert gen_meta["generation_time_seconds"] is not None
    assert gen_meta["generation_time_seconds"] >= 0.0
    assert STRIPPED_BC_KEYS.isdisjoint(gen_meta["simulator_config"].keys())

    # Verify manifest and trajectory Parquet outputs
    manifest_path = out_dir / "manifest.parquet"
    assert manifest_path.exists()
    df_manifest = pd.read_parquet(manifest_path)
    assert len(df_manifest) == 1
    assert df_manifest.shape[1] == 24
    assert df_manifest.loc[0, "status"] == "ACCEPTED"
    assert df_manifest.loc[0, "scenario_family"] == "no_event_control"

    traj_path = out_dir / "trajectories" / "S000000.parquet"
    assert traj_path.exists()
    df_traj = pd.read_parquet(traj_path)
    assert df_traj.shape[1] == 11
    assert len(df_traj) > 2

    # 2. Run `validate` subcommand on generated dataset
    monkeypatch.setattr(
        sys,
        "argv",
        ["data_generation", "validate", "--dataset", str(out_dir)],
    )
    main()
    val_out = capsys.readouterr().out
    assert "Total scenarios in manifest: 1" in val_out
    assert "Accepted: 1" in val_out
    assert "Missing parquet files: 0" in val_out
    assert "Dataset validation passed!" in val_out

    # 3. Run `coverage` subcommand on an initialized empty dataset directory
    empty_cov_dir = tmp_path / "empty_cov_dataset"
    empty_cov_dir.mkdir(parents=True, exist_ok=True)
    (empty_cov_dir / "metadata").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["data_generation", "coverage", "--dataset", str(empty_cov_dir)],
    )
    main()
    cov_out = capsys.readouterr().out
    assert "Coverage report generated:" in cov_out
    cov_json = json.loads((empty_cov_dir / "metadata" / "coverage.json").read_text())
    assert cov_json == {"error": "No data"}

    # Confirm live configs/simulation_config.json was never touched
    assert _sha256(LIVE_SIM_JSON_PATH) == before_hash
    assert LIVE_SIM_JSON_PATH.stat().st_mtime_ns == before_mtime

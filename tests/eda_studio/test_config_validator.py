"""Unit & acceptance tests for `eda_studio.config_schema`, `runner_bridge`, and `cli` (SPEC-EDA-V1.0 E-03)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time

from pydantic import ValidationError
import pytest
import yaml

from eda_studio import ImmutableArtifactError
from eda_studio.cli import (
    ENV_CONFIGS_DIR,
    ENV_DEFAULT_VIEW,
    ENV_PHYSICS_POOL_DIR,
    ENV_PROJECTIONS_DIR,
    build_parser,
    build_streamlit_command,
    default_streamlit_python,
    parse_app_context,
)
from eda_studio.config_schema import (
    DGv41Config,
    PrepareV41Config,
    discover_config_files,
    dump_yaml_canonical,
    estimate_campaign_resources,
    generate_unified_diff,
    load_and_validate_yaml,
    save_yaml_safely,
    validate_config_dict,
    validate_yaml_text,
)
from eda_studio.io_layer import DEFAULT_PHYSICS_POOL_DIR, DEFAULT_PROJECTIONS_DIR, REPO_ROOT
from eda_studio.runner_bridge import (
    OverwriteGuardError,
    build_audit_command,
    build_generate_command,
    build_prepare_ml_command,
    detect_physical_cores,
    launch_job,
    validate_safe_identifier,
)

PILOT_YAML = REPO_ROOT / "configs" / "dg_v4_1_pilot.yaml"
PROD_YAML = REPO_ROOT / "configs" / "dg_v4_1_prod.yaml"
PREPARE_YAML = REPO_ROOT / "configs" / "prepare_v4_1_1h_168h.yaml"


# ---------------------------------------------------------------------------
# Mandatory Acceptance Test E-03: Pydantic Catches SPEC-DG-V4.1 Violations
# ---------------------------------------------------------------------------


def test_pydantic_catches_v4_1_contract_violations() -> None:
    """E-03: Rejects n_interior_modes=39, alpha_eps=[0.5,0.9], cadence_s=1000, horizon lh=25/lf=230."""
    # Baseline: all real v4.1 configs on disk MUST validate cleanly
    pilot_model = load_and_validate_yaml(PILOT_YAML)
    prod_model = load_and_validate_yaml(PROD_YAML)
    prep_model = load_and_validate_yaml(PREPARE_YAML)
    assert isinstance(pilot_model, DGv41Config)
    assert isinstance(prod_model, DGv41Config)
    assert isinstance(prep_model, PrepareV41Config)

    pilot_raw = yaml.safe_load(PILOT_YAML.read_text(encoding="utf-8"))
    prep_raw = yaml.safe_load(PREPARE_YAML.read_text(encoding="utf-8"))

    # 1. Rank-deficient FIX-06 modal count: n_interior_modes=39 (with n_nodes=40, dst_i_orthonormal)
    bad_modes_dg = copy.deepcopy(pilot_raw)
    bad_modes_dg["phase2_projection"]["n_interior_modes"] = 39
    with pytest.raises(ValidationError, match="n_interior_modes"):
        validate_config_dict(bad_modes_dg)

    bad_modes_prep = copy.deepcopy(prep_raw)
    bad_modes_prep["phase2_projection"]["n_interior_modes"] = 39
    with pytest.raises(ValidationError, match="n_interior_modes"):
        validate_config_dict(bad_modes_prep)

    # 2. Gate B.3 ODD containment violations:
    #    - alpha_eps=[0.5, 0.9] excludes 1.0
    #    - k_c=[0.95, 1.15] excludes 0.9215
    #    - lhs_eps_drift_prior_kg_s=[-1.5, 1.0] excludes 1.55
    bad_alpha = copy.deepcopy(pilot_raw)
    bad_alpha["omega_sobol"]["alpha_eps"] = [0.5, 0.9]
    with pytest.raises(ValidationError, match="alpha_eps"):
        validate_config_dict(bad_alpha)

    bad_kc = copy.deepcopy(pilot_raw)
    bad_kc["omega_sobol"]["k_c"] = [0.95, 1.15]
    with pytest.raises(ValidationError, match="k_c"):
        validate_config_dict(bad_kc)

    bad_drift = copy.deepcopy(pilot_raw)
    bad_drift["omega_sobol"]["lhs_eps_drift_prior_kg_s"] = [-1.5, 1.0]
    with pytest.raises(ValidationError, match="lhs_eps_drift_prior_kg_s"):
        validate_config_dict(bad_drift)

    # 3. Non-telescoping cadence: cadence_s=1000 (1000 % 900 != 0)
    bad_cadence_dg = copy.deepcopy(pilot_raw)
    bad_cadence_dg["phase2_projection"]["cadence_s"] = 1000
    with pytest.raises(ValidationError, match="cadence_s"):
        validate_config_dict(bad_cadence_dg)

    bad_cadence_prep = copy.deepcopy(prep_raw)
    bad_cadence_prep["phase2_projection"]["cadence_s"] = 1000
    with pytest.raises(ValidationError, match="cadence_s"):
        validate_config_dict(bad_cadence_prep)

    # 4. Horizon overflow: lh=25, lf=230 at 3600s -> (24 + 230) h = 254 h > 240 h
    bad_horizon_dg = copy.deepcopy(pilot_raw)
    bad_horizon_dg["phase2_projection"]["lookback_knots_lh"] = 25
    bad_horizon_dg["phase2_projection"]["forecast_knots_lf"] = 230
    with pytest.raises(ValidationError, match="Horizon overflow"):
        validate_config_dict(bad_horizon_dg)

    bad_horizon_prep = copy.deepcopy(prep_raw)
    bad_horizon_prep["phase2_projection"]["lookback_knots_lh"] = 25
    bad_horizon_prep["phase2_projection"]["forecast_knots_lf"] = 230
    with pytest.raises(ValidationError, match="Horizon overflow"):
        validate_config_dict(bad_horizon_prep)

    # 5. Sobol exponent outside [4, 15]
    for bad_m in (3, 16):
        bad_sobol = copy.deepcopy(pilot_raw)
        bad_sobol["pool"]["sobol_exponent_m"] = bad_m
        with pytest.raises(ValidationError, match="sobol_exponent_m"):
            validate_config_dict(bad_sobol)

    # 6. Splits not summing to 1.0
    bad_splits = copy.deepcopy(pilot_raw)
    bad_splits["pool"]["splits"] = {"train": 0.70, "val": 0.20, "test": 0.20}
    with pytest.raises(ValidationError, match="sum to 1.0"):
        validate_config_dict(bad_splits)

    # 7. validate_yaml_text returns structured inline errors without raising
    model_none, errs = validate_yaml_text(dump_yaml_canonical(bad_alpha))
    assert model_none is None
    assert len(errs) >= 1
    assert any("alpha_eps" in e["msg"] or "alpha_eps" in e["loc"] for e in errs)


# ---------------------------------------------------------------------------
# Discovery, Resource Estimation, Diffing, Atomic Save, Runner Bridge & CLI
# ---------------------------------------------------------------------------


def test_config_discovery_and_resource_estimates() -> None:
    """Verify editable YAML discovery, read-only locking of simulation_config.json, and estimates."""
    entries = discover_config_files(REPO_ROOT / "configs")
    by_name = {e.name: e for e in entries}

    assert by_name["dg_v4_1_pilot.yaml"].editable is True
    assert by_name["dg_v4_1_pilot.yaml"].kind == "phase1_dg"
    assert by_name["dg_v4_1_prod.yaml"].editable is True
    assert by_name["prepare_v4_1_1h_168h.yaml"].editable is True
    assert by_name["prepare_v4_1_1h_168h.yaml"].kind == "phase2_prepare"

    assert by_name["simulation_config.json"].editable is False
    assert by_name["simulation_config.json"].kind == "protected_json"
    assert "read-only" in by_name["simulation_config.json"].readonly_reason.lower()

    est_pilot = estimate_campaign_resources(7, physical_cores=4)
    assert est_pilot.n_candidates == 128
    assert est_pilot.estimated_disk_mib == pytest.approx(0.62 * 128, rel=1e-3)

    est_prod = estimate_campaign_resources(11, physical_cores=4)
    assert est_prod.n_candidates == 2048
    assert est_prod.estimated_disk_mib == pytest.approx(0.62 * 2048, rel=1e-3)


def test_diff_preview_and_safe_atomic_yaml_save(tmp_path: Path) -> None:
    """Verify unified diff preview, atomic save on valid YAML, and blocking of invalid/JSON writes."""
    target_yaml = tmp_path / "custom_prepare.yaml"
    original_text = PREPARE_YAML.read_text(encoding="utf-8")
    target_yaml.write_text(original_text, encoding="utf-8")

    parsed = yaml.safe_load(original_text)
    parsed["phase2_projection"]["stride_train_h"] = 4
    updated_text = dump_yaml_canonical(parsed)

    diff = generate_unified_diff(original_text, updated_text, filename=target_yaml.name)
    assert "stride_train_h" in diff
    assert "--- a/custom_prepare.yaml" in diff
    assert "+++ b/custom_prepare.yaml" in diff

    result = save_yaml_safely(target_yaml, updated_text)
    assert result["kind"] == "phase2_prepare"
    assert Path(result["path"]).read_text(encoding="utf-8") == updated_text

    # Invalid update MUST raise ValidationError and leave on-disk file untouched
    bad_parsed = copy.deepcopy(parsed)
    bad_parsed["phase2_projection"]["cadence_s"] = 1000
    with pytest.raises(ValidationError):
        save_yaml_safely(target_yaml, bad_parsed)
    assert target_yaml.read_text(encoding="utf-8") == updated_text

    # Attempting to save to a .json file MUST raise ImmutableArtifactError
    with pytest.raises(ImmutableArtifactError):
        save_yaml_safely(tmp_path / "anything.json", updated_text)


def test_runner_bridge_commands_overwrite_guards_and_cancel(tmp_path: Path) -> None:
    """Verify physical core detection, CLI flag accuracy, overwrite guards, and SIGTERM cancel."""
    cores = detect_physical_cores()
    assert isinstance(cores, int) and cores >= 1

    # Valid command building
    cmd_prep = build_prepare_ml_command(
        PREPARE_YAML,
        view_id="pool-v4.1-pilot",
        projection_tag="proj_fresh_smoke_tag",
        physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
        projections_dir=DEFAULT_PROJECTIONS_DIR,
    )
    assert cmd_prep[1:4] == ["-m", "data_generation", "prepare-ml"]
    assert "--view-id" in cmd_prep and "pool-v4.1-pilot" in cmd_prep
    assert "--projection-tag" in cmd_prep and "proj_fresh_smoke_tag" in cmd_prep

    cmd_audit = build_audit_command(
        view_id="pool-v4.1-pilot",
        projection_tag="proj_1h_lh13_lf168_modal_scada",
        physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
        projections_dir=DEFAULT_PROJECTIONS_DIR,
    )
    assert cmd_audit[1:4] == ["-m", "data_generation", "audit"]
    assert "--smoke-dataloader" in cmd_audit
    assert "--verify-steady-branch-grad" in cmd_audit

    cmd_gen = build_generate_command(
        PILOT_YAML,
        campaign_id="cmp_fresh_202612",
        view_id="pool-v4.1-fresh",
        physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
    )
    assert cmd_gen[1:4] == ["-m", "data_generation", "generate"]
    workers_idx = cmd_gen.index("--workers")
    assert int(cmd_gen[workers_idx + 1]) == cores

    # Overwrite guards MUST block existing projection, existing campaign, and existing/sealed view
    with pytest.raises(OverwriteGuardError):
        build_prepare_ml_command(
            PREPARE_YAML,
            view_id="pool-v4.1-pilot",
            projection_tag="proj_1h_lh13_lf168_modal_scada",
            physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
            projections_dir=DEFAULT_PROJECTIONS_DIR,
        )

    with pytest.raises(OverwriteGuardError):
        build_generate_command(
            PILOT_YAML,
            campaign_id="cmp_202612_pilot_s128",
            view_id="pool-v4.1-brandnew",
            physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
        )

    with pytest.raises(OverwriteGuardError):
        build_generate_command(
            PILOT_YAML,
            campaign_id="cmp_brandnew",
            view_id="pool-v4.1-pilot",
            physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR,
        )

    # Sealed view in tmp_path is blocked
    sealed_pool = tmp_path / "pool"
    (sealed_pool / "views").mkdir(parents=True)
    (sealed_pool / "views" / "pool-sealed.json").write_text(
        json.dumps({"view_id": "pool-sealed", "sealed": True, "campaigns": []}),
        encoding="utf-8",
    )
    with pytest.raises(OverwriteGuardError):
        build_generate_command(
            PILOT_YAML,
            campaign_id="cmp_new",
            view_id="pool-sealed",
            physics_pool_dir=sealed_pool,
        )

    # Path traversal identifier rejected
    with pytest.raises(ValueError):
        validate_safe_identifier("../escape", "campaign_id")

    # Non-blocking SubprocessJob streaming + SIGTERM cancel
    job = launch_job(
        [
            sys.executable,
            "-c",
            "import time; print('line-1', flush=True); print('line-2', flush=True); time.sleep(30)",
        ],
        cwd=tmp_path,
        label="test-stream-cancel",
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and len(job.get_logs()) < 2:
        time.sleep(0.05)

    assert job.is_running is True
    assert job.status == "running"
    new_lines = job.read_new_lines()
    assert "line-1" in new_lines and "line-2" in new_lines
    assert job.read_new_lines() == []

    job.cancel(grace_timeout_s=3.0)
    assert job.is_running is False
    assert job.status == "cancelled"
    assert job.cancelled is True


def test_cli_streamlit_command_and_context_parsing() -> None:
    """Verify `eda_studio.cli` builds a safe shell=False streamlit command and parses context."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "--physics-pool-dir",
            "data/physics_pool",
            "--projections-dir",
            "data/projections",
            "--configs-dir",
            "configs",
            "--default-view",
            "pool-v4.1-pilot",
            "--port",
            "8599",
            "--headless",
        ]
    )
    cmd, env_overrides = build_streamlit_command(args)
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4].endswith("eda_studio/app.py")
    assert "--server.port" in cmd and "8599" in cmd
    assert "--server.headless" in cmd and "true" in cmd
    assert env_overrides[ENV_PHYSICS_POOL_DIR] == "data/physics_pool"
    assert env_overrides[ENV_PROJECTIONS_DIR] == "data/projections"
    assert env_overrides[ENV_CONFIGS_DIR] == "configs"
    assert env_overrides[ENV_DEFAULT_VIEW] == "pool-v4.1-pilot"

    # Context helper parses both env vars and passthrough CLI args
    sep_idx = cmd.index("--")
    ctx_from_cli = parse_app_context(argv=cmd[sep_idx + 1 :], environ={})
    assert ctx_from_cli["default_view"] == "pool-v4.1-pilot"
    ctx_from_env = parse_app_context(argv=[], environ=env_overrides)
    assert ctx_from_env == ctx_from_cli


def test_cli_prefers_repo_venv_and_respects_override(tmp_path: Path) -> None:
    """Verify `default_streamlit_python` auto-selects `<repo>/venv/bin/python` when Streamlit is installed."""
    # Real repo root has ./venv/bin/python + ./venv/bin/streamlit
    resolved = Path(default_streamlit_python(REPO_ROOT)).resolve()
    expected_venv = (REPO_ROOT / "venv" / "bin" / "python").resolve()
    if expected_venv.is_file() and (REPO_ROOT / "venv" / "bin" / "streamlit").is_file():
        assert resolved == expected_venv

    # Synthetic repo without venv falls back cleanly to sys.executable
    assert default_streamlit_python(tmp_path) == str(sys.executable)

    # Synthetic repo with executable venv/bin/python + venv/bin/streamlit is selected
    fake_bin = tmp_path / "venv" / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python"
    fake_st = fake_bin / "streamlit"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_st.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    assert Path(default_streamlit_python(tmp_path)) == fake_py

    # Explicit python_executable override is always honored
    args = build_parser().parse_args([])
    cmd_override, _ = build_streamlit_command(args, python_executable="/custom/bin/python")
    assert cmd_override[0] == "/custom/bin/python"

"""Unit & acceptance tests for `eda_studio.io_layer` (SPEC-EDA-V1.0 E-01 & E-02)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eda_studio import ImmutableArtifactError
from eda_studio.config_schema import save_yaml_safely
from eda_studio.io_layer import (
    BoundedLRUCache,
    CACHE_MAX_TRAJECTORIES,
    DEFAULT_PHYSICS_POOL_DIR,
    DEFAULT_PROJECTIONS_DIR,
    EXPECTED_PROJECTION_SCHEMA_ID,
    EXPECTED_TRAJECTORY_KNOTS,
    EXPECTED_TRAJECTORY_SCHEMA_ID,
    REPO_ROOT,
    assert_path_mutable,
    clear_all_caches,
    compute_file_sha256,
    discover_projections,
    discover_views,
    get_cache_stats,
    get_process_rss_mib,
    load_elevation_profile_csv,
    load_external_surrogate_predictions,
    load_projection_artifacts,
    load_scenario_trajectory_by_id,
    load_view_manifests,
    load_window_catalog,
    read_scenario_trajectory,
    read_scenario_windows,
    verify_lineage_live,
)

PILOT_VIEW_ID = "pool-v4.1-pilot"
PILOT_PROJ_TAG = "proj_1h_lh13_lf168_modal_scada"
SIM_CONFIG_JSON = REPO_ROOT / "configs" / "simulation_config.json"


# ---------------------------------------------------------------------------
# Mandatory Acceptance Test E-01: O(1) Lazy Row-Group Seek
# ---------------------------------------------------------------------------


def test_single_scenario_rowgroup_seek(monkeypatch: pytest.MonkeyPatch) -> None:
    """E-01: Load 1 scenario from `pool-v4.1-pilot` in < 25 ms, 961 rows, sibling shards unopened."""
    clear_all_caches()
    bundle = load_view_manifests(DEFAULT_PHYSICS_POOL_DIR, PILOT_VIEW_ID)
    manifest_df = bundle["manifest_df"]
    assert len(manifest_df) == 128

    # Pick a scenario inside a multi-shard campaign (train has part-0000 and part-0001;
    # plus sibling split=val, split=test, and OOD shards).
    train_rows = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    assert len(train_rows) >= 65
    target_row = train_rows.iloc[10]
    target_shard = Path(str(target_row["abs_file_path"])).resolve()
    target_rg = int(target_row["row_group_idx"])
    target_sid = str(target_row["scenario_id"])

    all_shards = {
        p.resolve()
        for p in (DEFAULT_PHYSICS_POOL_DIR / "campaigns" / "cmp_202612_pilot_s128" / "trajectories").rglob("*.parquet")
    }
    sibling_shards = all_shards - {target_shard}
    assert len(sibling_shards) >= 3, f"Expected multiple sibling shards, found {all_shards}"

    opened_parquet_files: list[Path] = []
    real_parquet_file = pq.ParquetFile

    def spy_parquet_file(source, *args, **kwargs):
        opened_parquet_files.append(Path(source).resolve())
        return real_parquet_file(source, *args, **kwargs)

    def forbidden_read_table(*args, **kwargs):
        raise AssertionError("pq.read_table() is strictly forbidden on trajectory shards!")

    monkeypatch.setattr(pq, "ParquetFile", spy_parquet_file)
    monkeypatch.setattr(pq, "read_table", forbidden_read_table)

    # One-time PyArrow threadpool/footer warmup on a distinct row group (rg=0),
    # then clear spy log and time a genuinely uncached seek to a different scenario (rg=target_rg).
    _ = read_scenario_trajectory(target_shard, 0, use_cache=False)
    opened_parquet_files.clear()

    # Execute uncached O(1) row-group seek to target scenario
    t0 = time.perf_counter()
    traj = read_scenario_trajectory(
        target_shard,
        target_rg,
        expected_rows=EXPECTED_TRAJECTORY_KNOTS,
        expected_scenario_id=target_sid,
        use_cache=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(traj, dict)
    assert len(traj["t_s"]) == 961
    assert traj["P_node_bar"].shape == (961, 40)
    assert traj["F_seg_kg_s"].shape == (961, 39)
    assert traj["T_node_K"].shape == (961, 40)
    assert traj["scenario_id"][0] == target_sid
    assert int(traj["t_s"][0]) == 0
    assert int(traj["t_s"][-1]) == 240 * 3600

    # Strict O(1) invariant: ONLY the target shard was opened; zero sibling shards touched.
    assert opened_parquet_files == [target_shard]
    assert set(opened_parquet_files).isdisjoint(sibling_shards)

    # SLA invariant E-01: < 25 ms single-scenario read
    assert elapsed_ms < 25.0, f"Single-scenario row-group seek took {elapsed_ms:.2f} ms (>= 25 ms SLA)"


# ---------------------------------------------------------------------------
# Mandatory Acceptance Test E-02: Strict Read-Only Immutability Guard
# ---------------------------------------------------------------------------


def test_immutability_guard_blocks_protected_writes(tmp_path: Path) -> None:
    """E-02: Blocking writes to simulation_config.json, data/physics_pool/, engine/, and sealed campaigns."""
    registry_json = DEFAULT_PHYSICS_POOL_DIR / "pool_registry.json"
    pilot_view_json = DEFAULT_PHYSICS_POOL_DIR / "views" / f"{PILOT_VIEW_ID}.json"

    before_sim_sha = compute_file_sha256(SIM_CONFIG_JSON)
    before_reg_sha = compute_file_sha256(registry_json)
    before_view_sha = compute_file_sha256(pilot_view_json)

    dummy_valid_prepare = (REPO_ROOT / "configs" / "prepare_v4_1_1h_168h.yaml").read_text(encoding="utf-8")

    # 1. Attempting to save over configs/simulation_config.json MUST raise ImmutableArtifactError
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(SIM_CONFIG_JSON)
    with pytest.raises(ImmutableArtifactError):
        save_yaml_safely(SIM_CONFIG_JSON, dummy_valid_prepare)

    # 2. Attempting to write anywhere inside data/physics_pool/ MUST raise ImmutableArtifactError
    for protected_target in [
        registry_json,
        pilot_view_json,
        DEFAULT_PHYSICS_POOL_DIR / "campaigns" / "cmp_202612_pilot_s128" / "hacked.yaml",
        DEFAULT_PHYSICS_POOL_DIR / "assets_lock" / "tamper.yaml",
    ]:
        with pytest.raises(ImmutableArtifactError):
            assert_path_mutable(protected_target)
        with pytest.raises(ImmutableArtifactError):
            save_yaml_safely(protected_target, dummy_valid_prepare)

    # 3. Attempting to write inside engine/ MUST raise ImmutableArtifactError
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(REPO_ROOT / "engine" / "simulation.py")

    # 4. Sealed campaign (dataset_card.json sealed=True) outside repo_root MUST also be blocked
    sealed_cmp_dir = tmp_path / "custom_pool" / "campaigns" / "cmp_sealed_001"
    sealed_cmp_dir.mkdir(parents=True)
    (sealed_cmp_dir / "dataset_card.json").write_text(
        json.dumps({"campaign_id": "cmp_sealed_001", "sealed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(sealed_cmp_dir / "config_resolved.yaml")

    # 5. Sealed campaign via chmod a-w on disk MUST also be blocked
    ro_cmp_dir = tmp_path / "custom_pool" / "campaigns" / "cmp_chmod_sealed"
    ro_cmp_dir.mkdir(parents=True)
    (ro_cmp_dir / "dataset_card.json").write_text(
        json.dumps({"campaign_id": "cmp_chmod_sealed", "sealed": False}),
        encoding="utf-8",
    )
    try:
        os.chmod(ro_cmp_dir, stat.S_IRUSR | stat.S_IXUSR)
        with pytest.raises(ImmutableArtifactError):
            assert_path_mutable(ro_cmp_dir / "extra.yaml")
    finally:
        os.chmod(ro_cmp_dir, stat.S_IRWXU)

    # 6. Sealed view JSON MUST also be blocked (directly and via sealed-campaign reference)
    sealed_view = tmp_path / "custom_views" / "pool-sealed.json"
    sealed_view.parent.mkdir(parents=True)
    sealed_view.write_text(json.dumps({"view_id": "pool-sealed", "sealed": True}), encoding="utf-8")
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(sealed_view)

    # View JSON in external pool referencing a sealed campaign (even without physics_pool_dir arg)
    ref_view = tmp_path / "custom_pool" / "views" / "pool-ref-sealed.json"
    ref_view.parent.mkdir(parents=True, exist_ok=True)
    ref_view.write_text(
        json.dumps({"view_id": "pool-ref-sealed", "campaigns": ["cmp_sealed_001"]}),
        encoding="utf-8",
    )
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(ref_view)

    # 7. Path-traversal (`../`) tricks resolving to protected paths MUST be blocked
    traversal_sim_cfg = REPO_ROOT / "data" / ".." / "configs" / "simulation_config.json"
    traversal_pool = REPO_ROOT / "data" / "projections" / ".." / "physics_pool" / "escaped.yaml"
    traversal_engine = REPO_ROOT / "configs" / ".." / "engine" / "transient_kernels.py"
    for tricky in (traversal_sim_cfg, traversal_pool, traversal_engine):
        with pytest.raises(ImmutableArtifactError):
            assert_path_mutable(tricky)
        with pytest.raises(ImmutableArtifactError):
            save_yaml_safely(tricky, dummy_valid_prepare)

    # 8. Symlink to simulation_config.json and dangling symlink into physics_pool MUST be blocked
    sym_sim_cfg = tmp_path / "innocent_link.yaml"
    sym_sim_cfg.symlink_to(SIM_CONFIG_JSON)
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(sym_sim_cfg)
    with pytest.raises(ImmutableArtifactError):
        save_yaml_safely(sym_sim_cfg, dummy_valid_prepare)

    dangling_pool_link = tmp_path / "dangling_pool_link.yaml"
    dangling_pool_link.symlink_to(DEFAULT_PHYSICS_POOL_DIR / "nonexistent_future_file.yaml")
    with pytest.raises(ImmutableArtifactError):
        assert_path_mutable(dangling_pool_link)
    with pytest.raises(ImmutableArtifactError):
        save_yaml_safely(dangling_pool_link, dummy_valid_prepare)

    # Verify SHA-256 digests of all real repository files are completely unchanged
    assert compute_file_sha256(SIM_CONFIG_JSON) == before_sim_sha
    assert compute_file_sha256(registry_json) == before_reg_sha
    assert compute_file_sha256(pilot_view_json) == before_view_sha


# ---------------------------------------------------------------------------
# Discovery, Lazy Phase-2 Windows, Caching, Lineage & Auxiliary Loaders
# ---------------------------------------------------------------------------


def test_view_and_projection_discovery_and_footers() -> None:
    """Verify schema-driven auto-discovery checks PyArrow footer sml.schema_id."""
    views = discover_views(DEFAULT_PHYSICS_POOL_DIR)
    pilot = next((v for v in views if v.view_id == PILOT_VIEW_ID), None)
    assert pilot is not None
    assert pilot.footer_verified is True
    assert pilot.trajectory_schema_id == EXPECTED_TRAJECTORY_SCHEMA_ID
    assert pilot.n_main_scenarios == 128
    assert pilot.n_ood_scenarios == 30
    assert pilot.n_total_scenarios == 158
    assert pilot.errors == []

    projs = discover_projections(DEFAULT_PROJECTIONS_DIR, view_id=PILOT_VIEW_ID)
    scada = next((p for p in projs if p.projection_tag == PILOT_PROJ_TAG), None)
    assert scada is not None
    assert scada.footer_verified is True
    assert scada.schema_id == EXPECTED_PROJECTION_SCHEMA_ID
    assert scada.cadence_s == 3600
    assert scada.lookback_lh == 13
    assert scada.forecast_lf == 168
    assert scada.n_modes == 38
    assert scada.n_segments == 39
    assert scada.n_windows_total == 1398
    assert scada.has_qa_report is True
    assert scada.has_normalization is True
    assert scada.has_modal_basis is True


def test_lazy_phase2_window_catalog_and_scenario_slice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Phase-2 catalog scans only scalar metadata cols and scenario reads stay lazy."""
    clear_all_caches()
    proj_dir = DEFAULT_PROJECTIONS_DIR / f"{PILOT_VIEW_ID}__{PILOT_PROJ_TAG}"

    def forbidden_read_table(*args, **kwargs):
        raise AssertionError("pq.read_table() must not be called on Phase-2 window shards!")

    monkeypatch.setattr(pq, "read_table", forbidden_read_table)

    cat = load_window_catalog(proj_dir, splits=["val"], use_cache=False)
    assert len(cat) == 114
    assert set(["split", "shard_relpath", "row_group_idx", "row_in_group", "scenario_id", "t0_s"]).issubset(
        cat.columns
    )

    sample_sid = str(cat["scenario_id"].iloc[0])
    wins = read_scenario_windows(proj_dir, sample_sid, split="val", catalog_df=cat, use_cache=False)
    assert len(wins) >= 1
    w0 = wins[0]
    assert w0["scenario_id"] == sample_sid
    assert w0["X_hist"].shape == (13, 6)
    assert w0["P_0_ends"].shape == (2,)
    assert w0["U_fut"].shape == (168, 4)
    assert w0["P_ends_fut"].shape == (168, 2)
    assert w0["mode_dP_bar"].shape == (168,)
    assert w0["mode_psi"].shape == (168, 38)
    assert w0["delta_F_seg"].shape == (168, 39)
    assert w0["linepack_kg"].shape == (168,)

    # Single-t0 slice
    single = read_scenario_windows(
        proj_dir, sample_sid, split="val", t0_s=int(w0["t0_s"]), catalog_df=cat, use_cache=False
    )
    assert len(single) == 1
    assert int(single[0]["t0_s"]) == int(w0["t0_s"])

    # Artifacts loader
    arts = load_projection_artifacts(proj_dir)
    assert arts["normalization"] is not None
    assert len(arts["normalization"]["stats"]) == 84
    assert arts["modal_basis"] is not None
    assert arts["modal_basis"]["psi"].shape == (38, 38)
    assert arts["qa_report"] is not None
    assert len(arts["qa_report"]["iso_5259_2_metrics"]) == 12


def test_bounded_lru_cache_eviction_and_mtime_invalidation(tmp_path: Path) -> None:
    """Verify BoundedLRUCache enforces max_entries and mtime key invalidates cached reads."""
    cache = BoundedLRUCache(max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # refreshes 'a'
    cache.set("c", 3)  # evicts 'b'
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert len(cache) == 2

    # Copy one small shard into tmp_path and verify mtime invalidation on read_scenario_trajectory
    src_shard = (
        DEFAULT_PHYSICS_POOL_DIR
        / "ood_packs"
        / "ood_v4_0_amplitude"
        / "trajectories"
        / "part-0000.parquet"
    )
    dst_shard = tmp_path / "part-0000.parquet"
    shutil.copy2(src_shard, dst_shard)

    clear_all_caches()
    t1 = read_scenario_trajectory(dst_shard, 0, use_cache=True)
    t2 = read_scenario_trajectory(dst_shard, 0, use_cache=True)
    assert t1 is t2  # cache hit

    # Bump mtime_ns -> forces cache miss and reload
    st = dst_shard.stat()
    os.utime(dst_shard, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    t3 = read_scenario_trajectory(dst_shard, 0, use_cache=True)
    assert t3 is not t1
    assert len(t3["t_s"]) == 961


def test_live_lineage_verifier_and_tamper_detection(tmp_path: Path) -> None:
    """Verify live SHA-256 lineage passes on pool-v4.1-pilot and flags tampered locked assets."""
    proj_dir = DEFAULT_PROJECTIONS_DIR / f"{PILOT_VIEW_ID}__{PILOT_PROJ_TAG}"
    res = verify_lineage_live(
        DEFAULT_PHYSICS_POOL_DIR,
        PILOT_VIEW_ID,
        projection_dir=proj_dir,
    )
    assert res["passed"] is True
    assert res["overall_status"] == "VERIFIED"
    assert res["assets_verified_count"] == 4
    assert res["assets_total_count"] == 4
    assert all(a["status"] == "MATCH" for a in res["assets"])
    assert res["simulation_config"]["status"] == "MATCH"
    assert len(res["json_cards"]) >= 5

    # Copy metadata + assets_lock into tmp_path and flip a byte in one locked asset
    fake_pool = tmp_path / "physics_pool"
    shutil.copytree(DEFAULT_PHYSICS_POOL_DIR / "assets_lock", fake_pool / "assets_lock")
    shutil.copy2(DEFAULT_PHYSICS_POOL_DIR / "pool_registry.json", fake_pool / "pool_registry.json")
    (fake_pool / "views").mkdir()
    shutil.copy2(
        DEFAULT_PHYSICS_POOL_DIR / "views" / f"{PILOT_VIEW_ID}.json",
        fake_pool / "views" / f"{PILOT_VIEW_ID}.json",
    )
    elev_locked_name = next(
        a["locked_filename"] for a in res["assets"] if a["asset_key"] == "elevation_survey"
    )
    tampered_file = fake_pool / "assets_lock" / elev_locked_name
    tampered_file.write_bytes(tampered_file.read_bytes() + b"\n# tampered\n")

    tampered_res = verify_lineage_live(fake_pool, PILOT_VIEW_ID)
    assert tampered_res["passed"] is False
    assert tampered_res["overall_status"] == "TAMPERED"
    elev_entry = next(a for a in tampered_res["assets"] if a["asset_key"] == "elevation_survey")
    assert elev_entry["status"] == "TAMPERED"


def test_elevation_and_external_surrogate_loaders_and_rss(tmp_path: Path) -> None:
    """Verify elevation_profile.csv loader, external .parquet/.npz surrogate loaders, and RSS budget."""
    elev = load_elevation_profile_csv(physics_pool_dir=DEFAULT_PHYSICS_POOL_DIR, n_nodes=40)
    assert elev["n_nodes"] == 40
    assert elev["x_nodes_m"].shape == (40,)
    assert elev["z_nodes_m"].shape == (40,)
    assert elev["x_seg_mid_km"].shape == (39,)
    assert elev["x_nodes_m"][0] == pytest.approx(0.0)
    assert elev["x_nodes_m"][-1] == pytest.approx(450_085.0)

    # External surrogate .npz loader
    p_ends = np.ones((2, 168, 2), dtype=np.float32) * 55.0
    npz_path = tmp_path / "gru_preds.npz"
    np.savez(
        npz_path,
        scenario_id=np.array(["s0001", "s0002"]),
        t0_s=np.array([43200, 86400], dtype=np.int32),
        P_ends_pred=p_ends,
        model_name=np.array("GRU-v1"),
    )
    loaded_npz = load_external_surrogate_predictions(npz_path)
    assert ("s0001", 43200) in loaded_npz
    assert loaded_npz[("s0001", 43200)]["P_ends_pred"].shape == (168, 2)
    assert loaded_npz[("s0001", 43200)]["model_name"] == "GRU-v1"

    # External surrogate .parquet loader
    pq_path = tmp_path / "fno_preds.parquet"
    df_pred = pd.DataFrame(
        {
            "scenario_id": ["s0001"],
            "t0_s": [43200],
            "P_in_pred": [np.linspace(60.0, 58.0, 168).tolist()],
            "P_out_pred": [np.linspace(55.0, 53.0, 168).tolist()],
            "model_name": ["FNO-v1"],
        }
    )
    pq.write_table(pa.Table.from_pandas(df_pred), pq_path)
    loaded_pq = load_external_surrogate_predictions(pq_path)
    assert ("s0001", 43200) in loaded_pq
    assert loaded_pq[("s0001", 43200)]["P_in_pred"].shape == (168,)
    assert loaded_pq[("s0001", 43200)]["P_ends_pred"].shape == (168, 2)

    # Look up a scenario by ID via manifest and confirm RSS stays bounded
    rss_before = get_process_rss_mib()
    row, traj = load_scenario_trajectory_by_id(
        DEFAULT_PHYSICS_POOL_DIR, PILOT_VIEW_ID, "cmp_202612_pilot_s128__s000004"
    )
    assert row["scenario_id"] == "cmp_202612_pilot_s128__s000004"
    assert len(traj["t_s"]) == 961
    rss_after = get_process_rss_mib()
    assert rss_after > 0.0
    assert (rss_after - rss_before) < 30.0, (
        f"Single-scenario load grew RSS by {rss_after - rss_before:.1f} MiB (>= 30 MiB)"
    )
    if "torch" not in sys.modules:
        assert rss_after < 250.0, f"Process RSS {rss_after:.1f} MiB exceeded 250 MiB ceiling"


def test_full_trajectory_cache_eviction_and_rss_ceiling() -> None:
    """Loading > 32 distinct scenarios caps trajectory cache at 32 entries and keeps RSS < 250 MiB."""
    clear_all_caches()
    rss_before = get_process_rss_mib()
    bundle = load_view_manifests(DEFAULT_PHYSICS_POOL_DIR, PILOT_VIEW_ID)
    df = bundle["manifest_df"].reset_index(drop=True)
    assert len(df) >= 36

    for idx in range(36):
        r = df.iloc[idx]
        traj = read_scenario_trajectory(
            r["abs_file_path"],
            int(r["row_group_idx"]),
            expected_scenario_id=str(r["scenario_id"]),
            use_cache=True,
        )
        assert len(traj["t_s"]) == 961

    stats = get_cache_stats()["trajectories"]
    assert stats["size"] == CACHE_MAX_TRAJECTORIES == 32
    rss_delta = get_process_rss_mib() - rss_before
    assert rss_delta < 80.0, f"Full 32-entry cache grew RSS by {rss_delta:.1f} MiB (>= 80 MiB)"

    # Enforce strict absolute < 250 MiB RSS ceiling unconditionally in a clean subprocess
    # (isolated from heavy sibling-test imports such as torch during full-repo pytest).
    probe_code = (
        "import json; "
        "from eda_studio.io_layer import ("
        "DEFAULT_PHYSICS_POOL_DIR, load_view_manifests, read_scenario_trajectory, "
        "get_cache_stats, get_process_rss_mib, clear_all_caches); "
        "clear_all_caches(); "
        "b = load_view_manifests(DEFAULT_PHYSICS_POOL_DIR, 'pool-v4.1-pilot'); "
        "df = b['manifest_df'].reset_index(drop=True); "
        "[read_scenario_trajectory(df.iloc[i]['abs_file_path'], int(df.iloc[i]['row_group_idx']), "
        "expected_scenario_id=str(df.iloc[i]['scenario_id']), use_cache=True) for i in range(36)]; "
        "print(json.dumps({'cache_size': get_cache_stats()['trajectories']['size'], "
        "'rss_mib': round(get_process_rss_mib(), 2)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        shell=False,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["cache_size"] == CACHE_MAX_TRAJECTORIES == 32
    assert payload["rss_mib"] < 250.0, (
        f"Isolated full 32-entry trajectory cache RSS {payload['rss_mib']:.2f} MiB >= 250 MiB ceiling"
    )


def test_parquet_histogram_mismatch_error_is_enriched(tmp_path: Path) -> None:
    """Verify PyArrow `<20` histogram mismatch errors include writer & venv remediation context."""
    from types import SimpleNamespace
    from eda_studio.io_layer import _read_parquet_table, _wrap_parquet_read_error

    fake_pf = SimpleNamespace(
        metadata=SimpleNamespace(created_by="parquet-cpp-arrow version 25.0.1"),
        read=lambda **kwargs: (_ for _ in ()).throw(OSError("Repetition level histogram size mismatch")),
    )
    target = tmp_path / "manifest.parquet"
    with pytest.raises(OSError) as exc_info:
        _read_parquet_table(fake_pf, target)  # type: ignore[arg-type]

    msg = str(exc_info.value)
    assert "Repetition level histogram size mismatch" in msg
    assert "parquet-cpp-arrow version 25.0.1" in msg
    assert "pyarrow>=20.0.0" in msg
    assert "./venv/bin/python -m eda_studio.cli" in msg

    # Unrelated OSErrors pass through untouched
    other = OSError("Permission denied")
    assert _wrap_parquet_read_error(other, target, None) is other

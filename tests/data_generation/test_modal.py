"""T-10, modal basis, %02d naming, Phase-2 projection compile & DataLoader tests (SPEC-DG-V4.1 FIX-06 & §7)."""

from __future__ import annotations

import json
import time

import numpy as np
import pyarrow.parquet as pq
import pytest
from torch.utils.data import DataLoader

from data_generation.modal import (
    N_INTERIOR_MODES,
    N_NODES,
    N_SEGMENTS,
    build_dst1_interior_basis,
    compute_chord_residual,
    delta_flow_column_names,
    fit_train_pod_svd_basis,
    load_modal_basis,
    mode_column_names,
    node_pressure_column_names,
    node_temperature_column_names,
    project_pressure_profile,
    reconstruct_pressure_profile,
    save_modal_basis,
    segment_flow_column_names,
)
from data_generation.observation import derive_scenario_seed_hex
from data_generation.prepare_ml import (
    EXPECTED_TENSOR_KEYS,
    FileLocalShuffleSampler,
    Phase2ProjectionConfig,
    ShardDataset,
    coarsen_trajectory_telescoping,
    compile_projection,
    create_shard_dataloader,
)


def test_dst1_38mode_orthonormality_and_bijection(tmp_path):
    """T-10: DST-I 38x38 basis satisfies ||Psi^T Psi - I_38||_inf < 1e-14 & float64 rec err < 1e-12 bar."""
    psi = build_dst1_interior_basis(N_NODES)
    assert psi.shape == (38, 38)
    assert psi.dtype == np.float64

    # Verify exact analytical DST-I formula Psi_{m, i} = sqrt(2/39) * sin((m+1)*pi*i/39)
    for m in (0, 1, 17, 37):
        for i in (1, 10, 38):
            expected = np.sqrt(2.0 / 39.0) * np.sin((m + 1) * np.pi * i / 39.0)
            assert abs(psi[m, i - 1] - expected) < 1e-15

    # Orthonormality to machine precision (< 1e-14)
    eye38 = np.eye(38, dtype=np.float64)
    err_left = float(np.max(np.abs(psi.T @ psi - eye38)))
    err_right = float(np.max(np.abs(psi @ psi.T - eye38)))
    assert err_left < 1e-14
    assert err_right < 1e-14

    # Exact chord residual endpoint zeros and float64 nodal reconstruction (< 1e-12 bar)
    rng = np.random.default_rng(42)
    s = np.linspace(0.0, 1.0, 40)
    P_true = (
        65.0
        - 5.0 * s[None, :]
        + 1.8 * np.sin(np.pi * s)[None, :]
        + 0.35 * np.sin(5.0 * np.pi * s)[None, :]
        + rng.normal(0.0, 0.25, size=(256, 40))
    )
    residual = compute_chord_residual(P_true)
    assert np.max(np.abs(residual[:, 0])) == 0.0
    assert np.max(np.abs(residual[:, -1])) == 0.0

    proj = project_pressure_profile(P_true, psi)
    assert proj["P_ends"].shape == (256, 2)
    assert proj["mode_dP_bar"].shape == (256,)
    assert proj["mode_coeffs"].shape == (256, 38)

    P_rec = reconstruct_pressure_profile(proj["P_ends"], proj["mode_coeffs"], psi)
    rec_err = float(np.max(np.abs(P_rec - P_true)))
    assert rec_err < 1e-12

    # Save / load roundtrip
    npz_path = save_modal_basis(tmp_path / "modal_basis.npz", psi, basis_type="dst_i_orthonormal")
    loaded = load_modal_basis(npz_path)
    np.testing.assert_array_equal(loaded["psi"], psi)
    assert loaded["basis_type"] == "dst_i_orthonormal"
    assert loaded["n_modes"] == 38
    assert loaded["orthonormality_err"] < 1e-14


def test_fix06_zero_padded_column_names():
    """FIX-06: Strict %02d zero-padding, exactly 38 modes (no 39th mode), sorted == numeric order."""
    modes = mode_column_names()
    assert len(modes) == 38
    assert modes[0] == "mode_psi_00"
    assert modes[-1] == "mode_psi_37"
    assert "mode_psi_38" not in modes
    assert modes == sorted(modes)

    dflows = delta_flow_column_names()
    assert len(dflows) == 39
    assert dflows[0] == "delta_F_seg_00"
    assert dflows[-1] == "delta_F_seg_38"
    assert dflows == sorted(dflows)

    p_cols = node_pressure_column_names()
    assert len(p_cols) == 40 and p_cols[0] == "P_node_00" and p_cols[-1] == "P_node_39"
    assert p_cols == sorted(p_cols)

    f_cols = segment_flow_column_names()
    assert len(f_cols) == 39 and f_cols[0] == "F_seg_00" and f_cols[-1] == "F_seg_38"

    t_cols = node_temperature_column_names()
    assert len(t_cols) == 40 and t_cols[0] == "T_node_00" and t_cols[-1] == "T_node_39"


def test_train_pod_svd_override_and_bijection(tmp_path):
    """Verify train_pod_svd produces an orthonormal 38x38 basis with exact float64 inversion."""
    rng = np.random.default_rng(7)
    s = np.linspace(0.0, 1.0, 40)
    P_train = 60.0 - 4.0 * s[None, :] + rng.normal(0.0, 0.5, size=(500, 40))
    P_test = 62.0 - 3.5 * s[None, :] + rng.normal(0.0, 0.5, size=(100, 40))

    r_int_train = compute_chord_residual(P_train)[:, 1:-1]
    psi_pod, svals = fit_train_pod_svd_basis(r_int_train)
    assert psi_pod.shape == (38, 38)
    assert svals.shape == (38,)
    assert float(np.max(np.abs(psi_pod.T @ psi_pod - np.eye(38)))) < 1e-13

    proj = project_pressure_profile(P_test, psi_pod)
    P_rec = reconstruct_pressure_profile(proj["P_ends"], proj["mode_coeffs"], psi_pod)
    assert float(np.max(np.abs(P_rec - P_test))) < 1e-12

    npz_path = save_modal_basis(
        tmp_path / "modal_pod.npz",
        psi_pod,
        basis_type="train_pod_svd",
        singular_values=svals,
        source_split="train",
    )
    loaded = load_modal_basis(npz_path)
    assert loaded["basis_type"] == "train_pod_svd"
    assert loaded["source_split"] == "train"
    np.testing.assert_array_equal(loaded["psi"], psi_pod)


def test_telescoping_coarsener_900s_to_3600s():
    """Verify exact 900s -> 3600s telescoping coarsener (§3.1.3)."""
    n_base = 961
    t_s = np.arange(n_base, dtype=np.int32) * 900
    inst = np.sin(t_s / 7200.0) + 60.0
    quad = np.cos(t_s / 5400.0) + 100.0
    traj = {
        "t_s": t_s,
        "P_in_bar": inst,
        "m_in_quad_kg_s": quad,
        "P_node_bar": np.repeat(inst[:, None], 40, axis=1),
    }
    coarse = coarsen_trajectory_telescoping(traj, cadence_s=3600, base_cadence_s=900)
    assert coarse["t_s"].shape == (241,)
    np.testing.assert_array_equal(coarse["t_s"], np.arange(241, dtype=np.int32) * 3600)
    np.testing.assert_array_equal(coarse["P_in_bar"], inst[::4])
    np.testing.assert_array_equal(coarse["P_node_bar"], traj["P_node_bar"][::4])
    assert coarse["m_in_quad_kg_s"][0] == quad[0]
    for m in range(1, 241):
        expected_mean = np.mean(quad[4 * m - 3 : 4 * m + 1])
        assert abs(coarse["m_in_quad_kg_s"][m] - expected_mean) < 1e-15


def _make_rich_synthetic_pool(n_train: int = 24, n_val: int = 6, n_test: int = 6):
    """Build synthetic 900s trajectories spanning all 38 modes & all 39 segment deviations."""
    rng = np.random.default_rng(2026)
    t_s = np.arange(961, dtype=np.int32) * 900
    t_h = t_s.astype(np.float64) / 3600.0
    s = np.linspace(0.0, 1.0, 40)
    items = []
    idx = 0
    for split_name, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for k in range(count):
            is_steady = (k % 3 == 0)
            p_in_0 = float(rng.uniform(52.0, 70.0))
            p_out_0 = p_in_0 - float(rng.uniform(3.0, 7.0))
            m_ss = float(rng.uniform(60.0, 125.0))
            eps_drift = float(rng.uniform(-1.5, 3.0))

            active = np.where(t_h <= 48.0, 0.0, 1.0) if is_steady else np.where(t_h <= 2.0, 0.0, 1.0)
            dm_in = active * rng.uniform(5.0, 18.0) * np.sin(2.0 * np.pi * t_h / rng.uniform(12.0, 48.0))
            dm_out = active * rng.uniform(3.0, 14.0) * np.cos(2.0 * np.pi * t_h / rng.uniform(16.0, 60.0))
            m_in = m_ss + dm_in
            m_out = m_ss + dm_out

            P_in = p_in_0 + active * rng.uniform(0.5, 3.0) * np.sin(2.0 * np.pi * t_h / 24.0)
            P_out = p_out_0 + active * rng.uniform(0.5, 2.5) * np.cos(2.0 * np.pi * t_h / 24.0)

            # Inject physical interior curvature across all spatial frequencies (mimicking terrain + wavemodes)
            spatial_kink = rng.normal(0.0, 0.15, size=(1, 40))
            spatial_kink[:, 0] = 0.0
            spatial_kink[:, -1] = 0.0
            wave = rng.normal(0.0, 0.02, size=(961, 40)) * active[:, None]
            wave[:, 0] = 0.0
            wave[:, -1] = 0.0
            P_node = (1.0 - s)[None, :] * P_in[:, None] + s[None, :] * P_out[:, None] + spatial_kink + wave
            P_node[:, 0] = P_in
            P_node[:, -1] = P_out

            seg_pos = np.linspace(-1.0, 1.0, 39)[None, :]
            F_seg = 0.5 * (m_in + m_out)[:, None] + seg_pos * (0.5 * (m_in - m_out)[:, None]) + rng.normal(0.0, 0.1, size=(961, 39)) * active[:, None]
            T_in = 319.15 + rng.uniform(-6.0, 6.0) + active * np.sin(2.0 * np.pi * t_h / 24.0)
            T_out = 291.01 + rng.uniform(-6.0, 6.0) + active * np.cos(2.0 * np.pi * t_h / 24.0)
            T_node = (1.0 - s)[None, :] * T_in[:, None] + s[None, :] * T_out[:, None]
            lp = 2.67e7 + np.cumsum(m_in - m_out) * 900.0

            meta = {
                "scenario_id": f"S_{split_name}_{idx:04d}",
                "campaign_id": "cmp_unit",
                "sobol_idx": idx,
                "seed_hex": derive_scenario_seed_hex(20261204, "cmp_unit", idx),
                "split": split_name,
                "alpha_eps": float(rng.uniform(0.6, 1.6)),
                "k_c": float(rng.uniform(0.8, 1.15)),
                "lhs_eps_drift_prior_kg_s": eps_drift,
            }
            traj = {
                "step_idx": np.arange(961, dtype=np.int16),
                "t_s": t_s,
                "is_steady_prefix": (t_s <= 172800) if is_steady else np.zeros(961, dtype=bool),
                "P_in_bar": P_in,
                "P_out_bar": P_out,
                "m_in_inst_kg_s": m_in,
                "m_out_inst_kg_s": m_out,
                "T_in_inst_K": T_in,
                "T_out_inst_K": T_out,
                "m_in_quad_kg_s": m_in.copy(),
                "m_out_quad_kg_s": m_out.copy(),
                "T_in_quad_K": T_in.copy(),
                "T_out_quad_K": T_out.copy(),
                "P_in_quad_bar": P_in.copy(),
                "P_out_quad_bar": P_out.copy(),
                "P_node_bar": P_node,
                "F_seg_kg_s": F_seg,
                "T_node_K": T_node,
                "linepack_eos_kg": lp,
                "linepack_baro_kg": lp.copy(),
                "linepack_flow_kg": lp.copy(),
                "m_steady_ref_kg": np.full(961, lp[0], dtype=np.float64),
                "recovery_95_flag": np.ones(961, dtype=bool),
            }
            items.append((meta, traj))
            idx += 1
    return items


def test_phase2_compile_normalization_and_dataloader_throughput(tmp_path):
    """End-to-end Phase-2 compile, train-only Welford bijection, and PyTorch DataLoader smoke."""
    pool_items = _make_rich_synthetic_pool(n_train=30, n_val=6, n_test=6)
    res = compile_projection(
        "configs/prepare_v4_1_1h_168h.yaml",
        view_id="pool-unit",
        projection_tag="proj_1h_lh13_lf168_modal_scada",
        projections_dir=tmp_path / "projections",
        trajectories_override=pool_items,
    )
    proj_dir = tmp_path / "projections" / "pool-unit__proj_1h_lh13_lf168_modal_scada"
    assert (proj_dir / "prepare_card.json").exists()
    assert (proj_dir / "modal_basis.npz").exists()
    assert (proj_dir / "normalization.json").exists()

    card = json.loads((proj_dir / "prepare_card.json").read_text(encoding="utf-8"))
    assert card["performance"]["n_pde_reruns"] == 0
    # Compile SLA: <= 8.0s / 1000 scenarios target, hard fail <= 30.0s / 1000 scenarios
    assert card["performance"]["compile_s_per_1000_scenarios"] < 30.0

    norm = json.loads((proj_dir / "normalization.json").read_text(encoding="utf-8"))
    assert norm["source_split"] == "train"
    assert set(norm["stats"].keys()) == set(EXPECTED_TENSOR_KEYS)
    assert "mode_psi_38" not in norm["stats"]

    # Every mean finite, every std > 1e-6 across all 84 tensor keys (incl. all 38 modes)
    for k, entry in norm["stats"].items():
        means = np.atleast_1d(entry["mean"])
        stds = np.atleast_1d(entry["std"])
        assert np.all(np.isfinite(means)), f"Non-finite mean in {k}"
        assert np.all(stds > 1e-6), f"Low std in {k}: {stds}"

    # Verify shard Parquet schema has strict %02d columns and float32 FixedSizeLists
    train_shard = proj_dir / "shards" / "train" / "shard_0000.parquet"
    pf = pq.ParquetFile(train_shard)
    col_names = set(pf.schema_arrow.names)
    assert EXPECTED_TENSOR_KEYS.issubset(col_names)
    assert "mode_psi_38" not in col_names

    # Verify ShardDataset + FileLocalShuffleSampler + multi-worker PyTorch DataLoader
    ds = ShardDataset.from_projection_dir(proj_dir, split="train", return_metadata=True)
    assert len(ds) == card["counts"]["n_windows_by_split"]["train"]
    loader = create_shard_dataloader(
        ds,
        batch_size=128,
        num_workers=4,
        seed=42,
        shuffle=True,
        persistent_workers=True,
    )

    # Warm up worker pool and measure sustained windows/s across 4 epochs
    _ = list(loader)
    t0 = time.perf_counter()
    n_seen = 0
    for ep in range(4):
        loader.sampler.set_epoch(ep)
        for batch in loader:
            assert batch["X_hist"].shape[1:] == (13, 6)
            assert batch["P_0_ends"].shape[1:] == (2,)
            assert batch["U_fut"].shape[1:] == (168, 4)
            assert batch["mode_psi"].shape[1:] == (168, 38)
            assert batch["delta_F_seg"].shape[1:] == (168, 39)
            n_seen += int(batch["X_hist"].shape[0])
    dt = time.perf_counter() - t0
    win_per_s = n_seen / max(dt, 1e-9)
    assert n_seen == 4 * len(ds)
    assert win_per_s >= 2000.0, f"DataLoader throughput {win_per_s:.1f} win/s < 2000 win/s"

    # Also verify standard DataLoader without custom collate_fn works seamlessly
    std_sampler = FileLocalShuffleSampler(ds, seed=0, shuffle=True)
    std_loader = DataLoader(ds, batch_size=64, sampler=std_sampler, num_workers=0)
    first_batch = next(iter(std_loader))
    assert first_batch["X_hist"].shape == (64, 13, 6)

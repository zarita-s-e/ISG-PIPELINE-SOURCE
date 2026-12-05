"""
T-14: Gate D Standalone PyTorch Physics Parity, Steady-Branch Autograd & Mini Pilot E2E Tests.

Mandatory SPEC-DG-V4.1 §9.1 test:
- ``test_GateD_torch_pvt_and_steady_autograd`` (T-14):
  * ``TorchPVTTable`` matches Phase-1 ``m0_eos`` within ``< 1e-4`` relative error.
  * Standalone differentiable algebraic steady-momentum solver with ``k_c.requires_grad_(True)``
    yields ``||dP_steady / dk_c||_inf <= 1e-12`` across all ``a_tau == 0`` steady batches.

Additional integration tests verify:
- Full v4.1 CLI workflow (``generate`` -> ``prepare-ml`` -> ``audit``) in ``tmp_path``.
- Hard-gate failure in ``cli audit`` exits with exact exit code ``2`` and emits valid
  ISO/IEC 5259-2:2024 ``qa_report.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data_generation import cli
from data_generation.qa_audit import (
    QA_FAILURE_EXIT_CODE,
    TorchPVTTable,
    TorchSteadyMomentumSolver,
    verify_steady_branch_and_torch_pvt,
)
from data_generation.runner import run_scenario_v4
from data_generation.sampling import ScenarioSpec, derive_scenario_seed


# ==============================================================================
# Mandatory Test T-14: Gate D TorchPVTTable Parity & Steady-Branch Autograd
# ==============================================================================


def test_GateD_torch_pvt_and_steady_autograd():
    """
    SPEC-DG-V4.1 T-14 (Gate D Pilot Smoke):
    1. Run real Phase-1 ``engine/`` v4 scenarios across diverse points in Omega.
    2. Verify ``TorchPVTTable`` matches Phase-1 ``m0_eos`` within ``< 1e-4`` relative error
       (both direct nodal EOS lookup and end-to-end via ``TorchSteadyMomentumSolver``,
       in both float64 and float32).
    3. Verify autograd with ``k_c.requires_grad_(True)`` yields
       ``||dP_steady / dk_c||_inf <= 1e-12`` on all ``a_tau == 0`` steady batches while
       ``||dP_steady / dalpha_eps||_inf > 0.1`` confirms live differentiability.
    """
    probe_points = [
        # (p_anchor_bar, m_ss_kg_s, alpha_eps, k_c, dT_season_K)
        (71.06325, 113.3, 1.00, 1.00, 0.0),
        (54.0, 68.0, 1.45, 0.84, -6.0),
        (68.5, 122.0, 0.70, 1.12, +6.0),
        (60.0, 92.0, 1.15, 0.922, -2.5),
    ]

    records = []
    for idx, (p_bar, m_ss, alpha_eps, k_c, dT) in enumerate(probe_points):
        seed_int, seed_hex = derive_scenario_seed(20261204, "cmp_t14_gated", idx)
        spec = ScenarioSpec(
            scenario_id=f"cmp_t14_gated__s{idx:06d}",
            campaign_id="cmp_t14_gated",
            sobol_idx=idx,
            seed_hex=seed_hex,
            seed_int=seed_int,
            alpha_eps=alpha_eps,
            k_c=k_c,
            lhs_eps_drift_prior_kg_s=0.0,
            p_anchor_bar=p_bar,
            m_ss_kg_s=m_ss,
            dT_season_K=dT,
            alpha_T_diurnal=1.0,
            m_max_feasible_kg_s=135.0,
            p_out_steady_bar=p_bar - 5.0,
            m_steady_est_kg=2.6e7,
            T_in_base_K=319.15 + dT,
            T_out_base_K=291.01 + dT,
            event_family="step_change",
            history_pattern="stable",
            thermal_regime="nominal",
            stratum_key="step_change__stable__nominal",
            is_steady_prefix=True,
            split="train",
            thermal_mode="pchip_instant",
            capacitance_policy="inlet",
        )
        rec = run_scenario_v4(spec, check_gates=False)
        assert rec.accepted is True
        # Sample steady-prefix knot t_0 = 24h (step_idx = 96, a_tau == 0)
        k0 = 96
        records.append(
            {
                "scenario_id": spec.scenario_id,
                "t0_s": int(rec.t_s[k0]),
                "a_tau": 0.0,
                "p_in_bar": float(rec.P_node_bar[k0, 0]),
                "m_ss_kg_s": float(rec.m_in_inst_kg_s[k0]),
                "T_in_K": float(rec.T_node_K[k0, 0]),
                "T_out_K": float(rec.T_node_K[k0, 39]),
                "alpha_eps": alpha_eps,
                "k_c": k_c,
                "m0_eos": float(rec.linepack_eos_kg[k0]),
                "P_node_bar": rec.P_node_bar[k0].copy(),
                "T_node_K": rec.T_node_K[k0].copy(),
            }
        )

    # 1. Verify via qa_audit.verify_steady_branch_and_torch_pvt (float64)
    res = verify_steady_branch_and_torch_pvt(batch_records=records)
    assert res["passed"] is True, f"Gate D steady verification failed: {res}"
    assert res["n_steady_windows"] == len(probe_points)
    assert res["max_m0_eos_rel_err"] < 1.0e-4
    assert res["max_steady_solver_m0_rel_err"] < 1.0e-4
    assert res["max_abs_grad_kc"] <= 1.0e-12
    assert res["max_abs_grad_alpha_eps"] > 0.1

    # 2. Direct float32 TorchPVTTable & TorchSteadyMomentumSolver check (mirrors shard dtype)
    pvt32 = TorchPVTTable(dtype=torch.float32)
    solver32 = TorchSteadyMomentumSolver(pvt_table=pvt32, dtype=torch.float32)
    p_in_t = torch.tensor([r["p_in_bar"] for r in records], dtype=torch.float32)
    m_ss_t = torch.tensor([r["m_ss_kg_s"] for r in records], dtype=torch.float32)
    t_in_t = torch.tensor([r["T_in_K"] for r in records], dtype=torch.float32)
    t_out_t = torch.tensor([r["T_out_K"] for r in records], dtype=torch.float32)
    alpha_t = torch.tensor([r["alpha_eps"] for r in records], dtype=torch.float32, requires_grad=True)
    kc_t = torch.tensor([r["k_c"] for r in records], dtype=torch.float32, requires_grad=True)
    m0_ref_t = torch.tensor([r["m0_eos"] for r in records], dtype=torch.float32)

    P_st, T_st, m0_hat = solver32.compute_steady_inventory(p_in_t, m_ss_t, t_in_t, t_out_t, alpha_t, kc_t)
    rel_err_f32 = float(torch.max(torch.abs(m0_hat - m0_ref_t) / m0_ref_t).item())
    assert rel_err_f32 < 1.0e-4, f"float32 m0_eos rel error {rel_err_f32:.3e} >= 1e-4"

    grad_kc_f32 = torch.autograd.grad(P_st.sum(), kc_t, allow_unused=True)[0]
    max_gkc_f32 = 0.0 if grad_kc_f32 is None else float(torch.max(torch.abs(grad_kc_f32)).item())
    assert max_gkc_f32 <= 1.0e-12, f"float32 ||dP_steady/dk_c||_inf = {max_gkc_f32:.3e} > 1e-12"


# ==============================================================================
# Mini E2E CLI Workflow Test (generate -> prepare-ml -> audit + Exit Code 2)
# ==============================================================================


def test_v4_cli_mini_e2e_and_exit_code_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Exercise the full v4.1 CLI lifecycle in an isolated ``tmp_path``:
    1. ``cli generate`` (2^4 = 16 Sobol + 3x2 OOD packs, 4 workers)
    2. ``cli prepare-ml`` (1h, L_H=13, L_F=168, 38-mode DST-I, Virtual SCADA)
    3. ``cli audit --verify-steady-branch-grad --smoke-dataloader`` -> exit 0 + valid qa_report.json
    4. Corrupt ``normalization.json`` std -> ``cli audit`` exits with exact code ``2``.
    """
    # Use a fast cached B4 stub only in this mini CLI plumbing test so it runs in ~8s
    # (Full PDE B4 calibration is verified directly in T-05 and the Gate D pilot).
    from data_generation import runner as runner_mod

    monkeypatch.setattr(
        runner_mod,
        "run_b4_calibration_reference",
        lambda **kwargs: {
            "capacitance_policy": "inlet",
            "k_c_engine_inlet": 0.942,
            "k_c_ols_inlet": 1.0 / 0.942,
            "eps_drift_inlet_kg_s": 1.56,
            "k_c_engine_split": 0.9217401351247732,
            "eps_drift_split_kg_s": 1.6044149544574624,
            "alpha_eps_ref": 1.0001371817822222,
            "converged": True,
        },
    )

    pool_dir = tmp_path / "physics_pool"
    proj_root = tmp_path / "projections"
    campaign_id = "cmp_mini_e2e_s16"
    view_id = "pool-v4.1-mini"
    proj_tag = "proj_1h_lh13_lf168_mini"

    gen_cfg = {
        "pool": {
            "physics_pool_dir": str(pool_dir),
            "projections_dir": str(proj_root),
            "campaign_id": campaign_id,
            "view_id": view_id,
            "master_seed": 20261204,
            "sobol_exponent_m": 5,  # 2^5 = 32 draws (balanced ~44% steady prefix / ~56% dynamic)
            "shard_scenarios_per_file": 64,
            "ood_counts": {
                "ood_v4_0_amplitude": 2,
                "ood_v4_0_corner_mhe": 2,
                "ood_v4_0_functional_zeroshot": 2,
            },
            "splits": {"train": 0.70, "val": 0.15, "test": 0.15},
        },
        "engine_v4": {
            "n_nodes": 40,
            "total_duration_h": 240.0,
            "steady_prefix_h": 48.0,
            "steady_prefix_fraction_min": 0.35,
            "base_cadence_s": 900,
            "quadrature_order": 16,
            "capacitance_policy": "inlet",
            "thermal_mode": "pchip_instant",
            "m_nom_tonnes": 26777.2,
            "recovery_ratio": 0.95,
        },
        "omega_sobol": {
            "sampler": "scrambled_sobol_pow2",
            "alpha_eps": [0.60, 1.60],
            "k_c": [0.80, 1.15],
            "lhs_eps_drift_prior_kg_s": [-1.50, 3.00],
            "p_anchor_node": "inlet",
            "p_anchor_bar": [48.0, 72.0],
            "m_ss_bounds_kg_s": [45.0, 135.0],
            "p_out_steady_floor_bar": 38.0,
            "dT_season_K": [-8.0, 8.0],
            "alpha_T_diurnal": [0.70, 1.30],
        },
    }
    gen_yaml = tmp_path / "dg_mini.yaml"
    gen_yaml.write_text(yaml.safe_dump(gen_cfg, sort_keys=False), encoding="utf-8")

    prep_cfg = {
        "pool": {"physics_pool_dir": str(pool_dir), "projections_dir": str(proj_root)},
        "phase2_projection": {
            "cadence_s": 3600,
            "base_cadence_s": 900,
            "lookback_knots_lh": 13,
            "forecast_knots_lf": 168,
            "stride_train_h": 6,
            "stride_eval_h": 12,
            "modal_basis": "dst_i_orthonormal",
            "n_interior_modes": 38,
            "shard_target_mb": 96,
            "row_group_size": 512,
            "virtual_scada": {
                "trajectory_first_order": True,
                "apply_inlet_drift": True,
                "u_fut_meter_frame": True,
                "sigma_p_bar": 0.03,
                "sigma_m_kg_s": 0.25,
                "sigma_T_K": 0.08,
                "enable_outlet_T_deadband": True,
                "outlet_T_deadband_K": 0.43,
            },
        },
    }
    prep_yaml = tmp_path / "prep_mini.yaml"
    prep_yaml.write_text(yaml.safe_dump(prep_cfg, sort_keys=False), encoding="utf-8")

    # Step 1: v4.1 CLI generate (workers=1 in-process since pytest already loaded torch)
    cli.main(
        [
            "generate",
            "--config",
            str(gen_yaml),
            "--campaign-id",
            campaign_id,
            "--view-id",
            view_id,
            "--workers",
            "1",
        ]
    )
    assert (pool_dir / "campaigns" / campaign_id / "dataset_card.json").is_file()
    assert (pool_dir / "views" / f"{view_id}.json").is_file()
    assert len(list((pool_dir / "assets_lock").iterdir())) == 4

    # Step 2: v4.1 CLI prepare-ml
    cli.main(
        [
            "prepare-ml",
            "--config",
            str(prep_yaml),
            "--view-id",
            view_id,
            "--projection-tag",
            proj_tag,
        ]
    )
    proj_dir = proj_root / f"{view_id}__{proj_tag}"
    assert (proj_dir / "prepare_card.json").is_file()
    assert (proj_dir / "normalization.json").is_file()
    assert (proj_dir / "modal_basis.npz").is_file()

    # Step 3: v4.1 CLI audit (passes with exit code 0)
    cli.main(
        [
            "audit",
            "--view-id",
            view_id,
            "--projection-tag",
            proj_tag,
            "--physics-pool-dir",
            str(pool_dir),
            "--projections-dir",
            str(proj_root),
            "--smoke-dataloader",
            "--verify-steady-branch-grad",
            "--n-mhe-scenarios",
            "4",
        ]
    )
    qa_path = proj_dir / "qa_report.json"
    assert qa_path.is_file()
    qa_report = json.loads(qa_path.read_text(encoding="utf-8"))
    assert qa_report["standard"] == "ISO/IEC 5259-2:2024"
    assert qa_report["overall_passed"] is True, f"Mini E2E audit failed: {qa_report['failed_gates']}"
    assert qa_report["exit_code"] == 0
    assert qa_report["pillars"]["gate_d"]["steady_branch_autograd"]["passed"] is True
    assert qa_report["pillars"]["gate_d"]["dataloader_smoke"]["passed"] is True

    # Step 4: Inject a hard-gate violation (collapse mode_psi_37 std <= 1e-6) -> MUST exit with code 2!
    norm_path = proj_dir / "normalization.json"
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    norm["stats"]["mode_psi_37"]["std"] = 1.0e-9
    norm_path.write_text(json.dumps(norm, indent=2), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "audit",
                "--view-id",
                view_id,
                "--projection-tag",
                proj_tag,
                "--physics-pool-dir",
                str(pool_dir),
                "--projections-dir",
                str(proj_root),
                "--n-mhe-scenarios",
                "2",
            ]
        )
    assert exc_info.value.code == QA_FAILURE_EXIT_CODE == 2
    qa_fail = json.loads(qa_path.read_text(encoding="utf-8"))
    assert qa_fail["overall_passed"] is False
    assert "Gate_C3_Normalization_Bijection" in qa_fail["failed_gates"]


def test_v4_cli_production_dirty_git_exits_code_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify `--production` on `cli generate` exits with code 2 when git working tree is dirty."""
    from data_generation import lineage as lineage_mod

    monkeypatch.setattr(
        lineage_mod,
        "get_git_lineage",
        lambda repo_root=lineage_mod.REPO_ROOT, require_clean=False: (
            (_ for _ in ()).throw(lineage_mod.DirtyRepositoryError("dirty tree"))
            if require_clean
            else {"git_sha": "deadbeef", "git_dirty": True, "dirty_file_count": 1}
        ),
    )

    cfg_yaml = tmp_path / "prod_check.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "pool": {
                    "physics_pool_dir": str(tmp_path / "physics_pool"),
                    "campaign_id": "cmp_dirty",
                    "view_id": "view_dirty",
                    "sobol_exponent_m": 4,
                },
                "engine_v4": {"n_nodes": 40, "base_cadence_s": 900},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "generate",
                "--config",
                str(cfg_yaml),
                "--campaign-id",
                "cmp_dirty",
                "--view-id",
                "view_dirty",
                "--workers",
                "1",
                "--production",
            ]
        )
    assert exc_info.value.code == 2


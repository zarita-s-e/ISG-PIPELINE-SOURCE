"""T-12 and Gate C.4 strictly causal baseline tests (SPEC-DG-V4.1 §8 Pillar C & §9.1)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np

from data_generation.baselines import (
    evaluate_baselines,
    get_baseline_physics_context,
    predict_causal_steady_weymouth,
    predict_damped_linear_extrap,
    predict_persistence,
)
from data_generation.modal import build_dst1_interior_basis
from data_generation.observation import VirtualSCADAConfig, apply_virtual_scada, derive_scenario_seed_hex
from data_generation.prepare_ml import Phase2ProjectionConfig, compile_projection
from engine.data_structures import DataFilesConfig, FluidConfig, OperatingConditions, PipelineConfig
from engine.friction import create_friction_factor_function
from engine.properties import (
    create_property_functions_from_npz,
    load_elevation_profile,
    temperature_profile,
)
from engine.steady_state import solve_steady_state


def _build_exact_steady_engine_batch(
    n_windows: int = 6,
    L_H: int = 13,
    L_F: int = 168,
    add_scada_noise: bool = True,
):
    """Generate steady-state windows from engine/ v4 at alpha_eps=1.0, eps_drift=0.0."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    raw_cfg = json.loads((repo_root / "configs" / "simulation_config.json").read_text(encoding="utf-8"))
    pipe_cfg = PipelineConfig(
        length=450085.0,
        diameter=float(raw_cfg["diameter"]),
        roughness=float(raw_cfg["roughness"]),
        elevation_change=0.0,
        n_nodes=40,
    )
    data_files = DataFilesConfig(
        pvt_lookup_file=str(repo_root / raw_cfg["pvt_file"]),
        elevation_file=str(repo_root / raw_cfg["elevation_file"]),
    )
    fluid_cfg = FluidConfig(name=str(raw_cfg["fluid_name"]))
    with contextlib.redirect_stdout(io.StringIO()):
        pipe_cfg.dz_array = load_elevation_profile(data_files, pipe_cfg)
        rho_fn, _, visc_fn = create_property_functions_from_npz(data_files, fluid_cfg)
        fluid_cfg.viscosity_func = visc_fn
        fric_fn = create_friction_factor_function(
            pipe_cfg, fluid_cfg, rho_fn, verbose=False, roughness_multiplier=1.0
        )

    rng = np.random.default_rng(12345)
    X_hist = np.empty((n_windows, L_H, 6), dtype=np.float32)
    P_0_ends = np.empty((n_windows, 2), dtype=np.float32)
    U_fut = np.empty((n_windows, L_F, 4), dtype=np.float32)
    P_ends_fut = np.empty((n_windows, L_F, 2), dtype=np.float32)
    window_class = np.full(n_windows, "steady_state", dtype=object)

    scada_cfg = VirtualSCADAConfig(
        sigma_p_bar=0.03 if add_scada_noise else 0.0,
        sigma_m_kg_s=0.25 if add_scada_noise else 0.0,
        sigma_T_K=0.08 if add_scada_noise else 0.0,
        enable_outlet_T_deadband=add_scada_noise,
        outlet_T_deadband_K=0.43,
        apply_inlet_drift=True,
        u_fut_meter_frame=True,
    )

    p_in_grid = np.linspace(54.0, 71.0, n_windows)
    m_grid = np.linspace(65.0, 120.0, n_windows)

    for w in range(n_windows):
        p_in_bar = float(p_in_grid[w])
        m_ss = float(m_grid[w])
        T_in = 319.15 + float(rng.uniform(-4.0, 4.0))
        T_out = 291.01 + float(rng.uniform(-4.0, 4.0))
        op = OperatingConditions(
            mass_flow=m_ss,
            p_inlet=p_in_bar * 1.0e5,
            p_outlet=50.0e5,
            T_inlet=T_in,
            T_outlet=T_out,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            p_ss_Pa = solve_steady_state(pipe_cfg, fluid_cfg, op, rho_fn, fric_fn, fixed_mass_flow=True)

        p_in_true = float(p_ss_Pa[0] * 1.0e-5)
        p_out_true = float(p_ss_Pa[-1] * 1.0e-5)

        total_steps = L_H + L_F
        traj_1h = {
            "P_in_bar": np.full(total_steps, p_in_true, dtype=np.float64),
            "P_out_bar": np.full(total_steps, p_out_true, dtype=np.float64),
            "m_in_quad_kg_s": np.full(total_steps, m_ss, dtype=np.float64),
            "m_out_quad_kg_s": np.full(total_steps, m_ss, dtype=np.float64),
            "T_in_quad_K": np.full(total_steps, T_in, dtype=np.float64),
            "T_out_quad_K": np.full(total_steps, T_out, dtype=np.float64),
        }
        obs = apply_virtual_scada(
            traj_1h,
            eps_drift_kg_s=0.0,
            rng_obs=np.random.default_rng(1000 + w),
            config=scada_cfg,
        )
        X_hist[w] = obs["X_obs_full"][:L_H].astype(np.float32)
        P_0_ends[w] = X_hist[w, -1, [0, 3]]
        U_fut[w] = obs["U_sched_full"][L_H : L_H + L_F].astype(np.float32)
        P_ends_fut[w, :, 0] = p_in_true
        P_ends_fut[w, :, 1] = p_out_true

    return {
        "X_hist": X_hist,
        "P_0_ends": P_0_ends,
        "U_fut": U_fut,
        "P_ends_fut": P_ends_fut,
        "window_class": window_class,
    }


def test_causal_weymouth_uses_zero_future_pressure():
    """T-12: Replacing P_ends_fut with NaN prior to evaluate_baselines() yields finite errors & steady RMSE < 0.35 bar."""
    batch = _build_exact_steady_engine_batch(n_windows=6, L_H=13, L_F=168, add_scada_noise=True)
    ground_truth = {
        "P_ends_fut": batch["P_ends_fut"].copy(),
        "window_class": batch["window_class"].copy(),
    }

    # Poison P_ends_fut with NaN in the input mapping before invoking evaluate_baselines().
    poisoned_inputs = dict(batch)
    poisoned_inputs["P_ends_fut"] = np.full_like(batch["P_ends_fut"], np.nan)

    # 1. Calling with poisoned inputs + separate ground-truth scoring targets MUST succeed with finite errors.
    report = evaluate_baselines(
        poisoned_inputs,
        targets=ground_truth,
        cadence_s=3600.0,
        return_predictions=True,
    )
    for bname in ("persistence", "causal_steady_weymouth", "damped_linear_extrap"):
        p_hat = report["predictions"][bname]["P_ends_hat"]
        assert p_hat.shape == (6, 168, 2)
        assert np.all(np.isfinite(p_hat)), f"{bname} produced non-finite predictions!"

        ss_metrics = report["baselines"][bname]["steady_state"]
        assert ss_metrics["predictions_all_finite"] is True
        assert np.isfinite(ss_metrics["rmse_bar"])
        assert np.isfinite(ss_metrics["mae_bar"])
        assert np.isfinite(ss_metrics["p95_bar"])

    # Quantitative T-12 criterion: steady_state causal_steady_weymouth RMSE < 0.35 bar at alpha_eps=1.0, eps_drift=0
    weymouth_ss_rmse = report["baselines"]["causal_steady_weymouth"]["steady_state"]["rmse_bar"]
    assert weymouth_ss_rmse < 0.35, f"steady_state Weymouth RMSE={weymouth_ss_rmse:.4f} bar >= 0.35 bar"

    # 2. Even calling evaluate_baselines(poisoned_inputs) with NO separate targets must still produce
    #    100% finite predictions (proving predictors never read P_ends_fut).
    report_no_gt = evaluate_baselines(poisoned_inputs, cadence_s=3600.0, return_predictions=True)
    for bname in ("persistence", "causal_steady_weymouth", "damped_linear_extrap"):
        assert np.all(np.isfinite(report_no_gt["predictions"][bname]["P_ends_hat"]))
        np.testing.assert_allclose(
            report_no_gt["predictions"][bname]["P_ends_hat"],
            report["predictions"][bname]["P_ends_hat"],
            atol=0.0,
        )


def test_upstream_steady_inversion_matches_engine_steady_solver():
    """Verify upstream steady marching is the exact algebraic inverse of engine/steady_state.py."""
    ctx = get_baseline_physics_context()
    p_nodes_bar, m_eos = ctx.upstream_steady_profile_and_inventory(
        p_out_bar=65.78325,
        m_bar=113.3,
        T_in_K=319.15,
        T_out_K=291.01,
    )
    # Nominal PipeTwin-450 steady baseline: P_in = 71.063 bar, M0 = 26,777.15 t
    assert abs(p_nodes_bar[0] - 71.06325) < 0.05
    assert abs(m_eos / 1e3 - 26777.15) < 10.0

    # Roundtrip inventory inversion via brentq
    p_in_sol, p_out_sol = ctx.solve_p_ends_for_inventory(
        M_target_kg=m_eos,
        m_bar=113.3,
        T_in_K=319.15,
        T_out_K=291.01,
    )
    assert abs(p_out_sol - 65.78325) < 1e-4
    assert abs(p_in_sol - p_nodes_bar[0]) < 1e-4


def test_causal_weymouth_tracks_packing_and_damped_extrap_clips():
    """Verify packing raises Weymouth predicted pressure & damped_linear_extrap clips to [10, 100] bar."""
    batch = _build_exact_steady_engine_batch(n_windows=1, L_H=13, L_F=24, add_scada_noise=False)
    # Impose net packing (+15 kg/s inlet surplus for 24h => +1,296 t linepack increase => pressure rises)
    u_pack = batch["U_fut"].copy()
    u_pack[0, :, 0] += 15.0
    pred_w = predict_causal_steady_weymouth(batch["X_hist"], batch["P_0_ends"], u_pack, cadence_s=3600.0)
    pred_p = predict_persistence(batch["X_hist"], batch["P_0_ends"], u_pack, cadence_s=3600.0)

    # Packing must strictly increase predicted pressures and inventory over persistence
    assert pred_w["P_ends_hat"][0, -1, 0] > pred_p["P_ends_hat"][0, -1, 0] + 1.0
    assert pred_w["P_ends_hat"][0, -1, 1] > pred_p["P_ends_hat"][0, -1, 1] + 1.0
    assert pred_w["linepack_hat_kg"][0, -1] > pred_w["linepack_hat_kg"][0, 0] + 1.0e6

    # Damped linear extrap: steep upward slope saturates via tau_damp=6h and clips at 100.0 bar
    x_steep = batch["X_hist"].copy()
    # +15 bar/h over final 3h -> 6h * 15 = +90 bar delta => must clip to 100.0 bar
    x_steep[0, -4:, 0] = np.array([45.0, 60.0, 75.0, 90.0], dtype=np.float32)
    x_steep[0, -4:, 3] = np.array([55.0, 40.0, 25.0, 12.0], dtype=np.float32)
    p0_steep = x_steep[:, -1, [0, 3]]
    pred_d = predict_damped_linear_extrap(x_steep, p0_steep, u_pack, cadence_s=3600.0)
    assert float(np.max(pred_d["P_ends_hat"])) <= 100.0
    assert float(np.min(pred_d["P_ends_hat"])) >= 10.0
    assert float(pred_d["P_ends_hat"][0, -1, 0]) == 100.0
    assert float(pred_d["P_ends_hat"][0, -1, 1]) == 10.0


def test_evaluate_baselines_from_projection_dir(tmp_path):
    """Verify Gate C.4 directory-based evaluation across val, test, and ood_* splits."""
    ctx = get_baseline_physics_context()
    p_nodes_bar, m_eos = ctx.upstream_steady_profile_and_inventory(65.78325, 113.3, 319.15, 291.01)

    t_s = np.arange(961, dtype=np.int32) * 900
    t_h = t_s.astype(np.float64) / 3600.0
    s = np.linspace(0.0, 1.0, 40)
    rng = np.random.default_rng(77)

    items = []
    for idx, sp in enumerate(("train", "train", "train", "val", "test", "ood_v4_0_amplitude")):
        active = np.where(t_h <= 48.0, 0.0, 1.0) if (idx % 2 == 0) else np.where(t_h <= 2.0, 0.0, 1.0)
        dm = active * 8.0 * np.sin(2.0 * np.pi * t_h / 24.0)
        m_in = 113.3 + dm
        m_out = 113.3 + 0.7 * dm
        kink = rng.normal(0.0, 0.05, size=(1, 40))
        kink[:, 0] = 0.0
        kink[:, -1] = 0.0
        P_node = p_nodes_bar[None, :] + active[:, None] * 0.5 * np.sin(2.0 * np.pi * t_h / 24.0)[:, None] + kink
        P_node[:, 0] = p_nodes_bar[0] + active * 0.5 * np.sin(2.0 * np.pi * t_h / 24.0)
        P_node[:, -1] = p_nodes_bar[-1] + active * 0.4 * np.sin(2.0 * np.pi * t_h / 24.0)
        F_seg = (
            0.5 * (m_in + m_out)[:, None]
            + np.linspace(-1.0, 1.0, 39)[None, :] * (0.5 * (m_in - m_out)[:, None])
            + 0.05 * rng.normal(size=(961, 39))
        )
        T_in = 319.15 + rng.uniform(-2.0, 2.0) + 0.5 * np.sin(2.0 * np.pi * t_h / 24.0)
        T_out = 291.01 + rng.uniform(-2.0, 2.0) + 0.4 * np.cos(2.0 * np.pi * t_h / 24.0)
        T_node = (1.0 - s)[None, :] * T_in[:, None] + s[None, :] * T_out[:, None]
        lp = m_eos + np.cumsum(m_in - m_out) * 900.0
        meta = {
            "scenario_id": f"S_{sp}_{idx}",
            "campaign_id": "cmp_b",
            "sobol_idx": idx,
            "seed_hex": derive_scenario_seed_hex(20261204, "cmp_b", idx),
            "split": sp,
            "alpha_eps": 1.0,
            "k_c": 1.0,
            "lhs_eps_drift_prior_kg_s": 0.0,
        }
        traj = {
            "step_idx": np.arange(961, dtype=np.int16),
            "t_s": t_s,
            "is_steady_prefix": (t_s <= 172800) if (idx % 2 == 0) else np.zeros(961, dtype=bool),
            "P_in_bar": P_node[:, 0],
            "P_out_bar": P_node[:, -1],
            "m_in_inst_kg_s": m_in,
            "m_out_inst_kg_s": m_out,
            "T_in_inst_K": T_in,
            "T_out_inst_K": T_out,
            "m_in_quad_kg_s": m_in.copy(),
            "m_out_quad_kg_s": m_out.copy(),
            "T_in_quad_K": T_in.copy(),
            "T_out_quad_K": T_out.copy(),
            "P_in_quad_bar": P_node[:, 0].copy(),
            "P_out_quad_bar": P_node[:, -1].copy(),
            "P_node_bar": P_node,
            "F_seg_kg_s": F_seg,
            "T_node_K": T_node,
            "linepack_eos_kg": lp,
            "linepack_baro_kg": lp.copy(),
            "linepack_flow_kg": lp.copy(),
            "m_steady_ref_kg": np.full(961, m_eos, dtype=np.float64),
            "recovery_95_flag": np.ones(961, dtype=bool),
        }
        items.append((meta, traj))

    compile_projection(
        "configs/prepare_v4_1_1h_168h.yaml",
        view_id="pool-b",
        projection_tag="proj_b",
        projections_dir=tmp_path / "projections",
        trajectories_override=items,
    )
    proj_dir = tmp_path / "projections" / "pool-b__proj_b"
    scorecard = evaluate_baselines(proj_dir, max_windows_per_split=4)
    assert set(scorecard["splits"].keys()) == {"val", "test", "ood_v4_0_amplitude"}
    for sp, sp_res in scorecard["splits"].items():
        for bname in ("persistence", "causal_steady_weymouth", "damped_linear_extrap"):
            ov = sp_res["baselines"][bname]["overall"]
            assert ov["n_windows"] > 0
            assert np.isfinite(ov["rmse_bar"])
            assert np.isfinite(ov["mae_bar"])
            assert np.isfinite(ov["p95_bar"])

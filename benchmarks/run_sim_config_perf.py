"""
Dedicated performance & accuracy benchmark for `configs/simulation_config.json`
(the 371-hour / 15.46-day, N=40 field-matched PipeTwin-450 transient simulation),
designed for both local multi-core CPU and Google Colab GPU (T4 / L4 / V100 / A100)
execution.

Usage:
    python -m benchmarks.run_sim_config_perf --output-dir /tmp/sim_config_perf --plot
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .common import (
    REPO_ROOT,
    build_simulation_config_batch,
    build_simulation_config_case,
    case_to_batch,
    compute_accuracy_metrics,
    compute_reference_solution,
    load_shipped_kelvin_pvt_and_survey,
)
from .cpu_profiling import profile_baseline_engine
from .cpu_solvers import (
    solve_numba_batch_prange,
    solve_numba_batch_rk45_prange,
    solve_numba_rk4,
    solve_numba_rk45,
    solve_scipy,
)
from .gpu_solvers import (
    JAX_AVAILABLE,
    TORCH_AVAILABLE,
    get_compute_environment,
    list_available_gpu_backends,
    solve_batched,
)


def _run_exact_engine_simulation_config(repeats: int = 1) -> Dict[str, Any]:
    """
    Execute the exact unmodified `engine.simulation.run_pipeline_simulation`
    configured directly from
    `configs/simulation_config.json` (`N=40`, `t_end=1,335,600 s`, `rtol=1e-5`,
    `atol=1e-5`, `max_step=14.0`, `drift_info` enabled, inlet/outlet CSV schedules).
    """
    from scipy.interpolate import interp1d

    import engine as pipe_engine

    assets = load_shipped_kelvin_pvt_and_survey()
    cfg = assets["cfg"]

    inlet_csv = REPO_ROOT / "data" / Path(cfg["inlet_file"]).name
    outlet_csv = REPO_ROOT / "data" / Path(cfg["outlet_file"]).name
    df_in = pd.read_csv(inlet_csv)
    df_out = pd.read_csv(outlet_csv)
    df_in.columns = [c.strip() for c in df_in.columns]
    df_out.columns = [c.strip() for c in df_out.columns]

    def _extract_times_hr(df_sched: pd.DataFrame) -> np.ndarray:
        col_map = {c.upper(): c for c in df_sched.columns}
        for cand in ("TIME_H", "T_HOURS", "ELAPSED_H"):
            if cand in col_map:
                vals = pd.to_numeric(df_sched[col_map[cand]], errors="raise").to_numpy(dtype=np.float64)
                return vals - vals[0]
        if pd.api.types.is_numeric_dtype(df_sched.iloc[:, 0]):
            vals = pd.to_numeric(df_sched.iloc[:, 0], errors="raise").to_numpy(dtype=np.float64)
            return vals - vals[0]
        t_dt = pd.to_datetime(df_sched.iloc[:, 0])
        return ((t_dt - t_dt.iloc[0]).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)

    in_times_hr = _extract_times_hr(df_in)
    out_times_hr = _extract_times_hr(df_out)
    in_col_map = {c.upper(): c for c in df_in.columns}
    out_col_map = {c.upper(): c for c in df_out.columns}
    in_vals = (
        df_in[in_col_map["INLET Q"]].to_numpy(dtype=np.float64)
        if "INLET Q" in in_col_map
        else df_in.iloc[:, 1].to_numpy(dtype=np.float64)
    )
    out_vals = (
        df_out[out_col_map["OUTLET Q"]].to_numpy(dtype=np.float64)
        if "OUTLET Q" in out_col_map
        else df_out.iloc[:, 1].to_numpy(dtype=np.float64)
    )

    def make_absolute_bc(times_hr: np.ndarray, values: np.ndarray, transition: float):
        time_points: List[float] = []
        flow_vals: List[float] = []
        current_val = float(values[0])
        t_trans = float(transition)
        for i in range(len(times_hr)):
            t_start = float(times_hr[i]) * 3600.0
            new_val = float(values[i])
            if i > 0 and t_start < time_points[-1]:
                time_points.pop()
                flow_vals.pop()
                time_points.append(t_start)
                flow_vals.append(new_val)
            else:
                time_points.append(t_start)
                flow_vals.append(current_val)
                time_points.append(t_start + t_trans)
                flow_vals.append(new_val)
            current_val = new_val
        time_points.append(1e10)
        flow_vals.append(current_val)
        interp_func = interp1d(
            np.array(time_points),
            np.array(flow_vals),
            kind="linear",
            bounds_error=False,
            fill_value=(flow_vals[0], flow_vals[-1]),
        )
        return lambda t: float(interp_func(t))

    wall_times: List[float] = []
    ode_times: List[float] = []
    res_last: Dict[str, Any] = {}

    for _ in range(max(1, repeats)):
        pipe = pipe_engine.PipelineConfig(
            length=assets["length"],
            diameter=float(cfg["diameter"]),
            roughness=float(cfg["roughness"]),
            elevation_change=float(assets["z_survey"][-1] - assets["z_survey"][0]),
            n_nodes=int(cfg["n_nodes"]),
        )
        fluid = pipe_engine.FluidConfig(name=str(cfg["fluid_name"]), viscosity=None)
        op = pipe_engine.OperatingConditions(
            mass_flow=float(cfg["mass_flow"]),
            p_inlet=float(cfg["p_inlet"]),
            p_outlet=float(cfg["p_outlet"]),
            T_inlet=float(cfg["T_inlet"]),
            T_outlet=float(cfg["T_outlet"]),
            outlet_trip_pressure=(float(cfg["outlet_trip_pressure_barg"]) + 1.01325) * 1e5
            if cfg.get("outlet_trip_pressure_barg") is not None
            else None,
        )
        sim_cfg = pipe_engine.SimulationConfig(
            t_end=float(cfg["t_end"]),
            rtol=float(cfg["rtol"]),
            atol=float(cfg["atol"]),
            max_step=float(cfg["max_step"]),
            use_lookup_table=False,
            use_lru_cache=bool(cfg.get("use_lru_cache", True)),
            lookup_table_points=2000,
        )
        files = pipe_engine.DataFilesConfig(
            pvt_lookup_file=assets["pvt_path"],
            elevation_file=assets["elev_path"],
        )
        bc_override = pipe_engine.BoundaryConditions(
            inlet_flow_func=make_absolute_bc(
                in_times_hr, in_vals, float(cfg.get("inlet_transition", 3600.0))
            ),
            outlet_flow_func=make_absolute_bc(
                out_times_hr, out_vals, float(cfg.get("outlet_transition", 3600.0))
            ),
            Tinlet_func=lambda t, ti=float(cfg["T_inlet"]): ti,
            Toutlet_func=lambda t, to=float(cfg["T_outlet"]): to,
        )

        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            res_last = pipe_engine.run_pipeline_simulation(
                pipe,
                fluid,
                op,
                sim_cfg,
                files,
                verbose=False,
                boundary_conditions_override=bc_override,
                kc_multiplier=float(cfg.get("kc_multiplier", 1.0)),
                drift_info=cfg.get("drift_info"),
            )
        wall_times.append(time.perf_counter() - t0)
        ode_times.append(float(res_last.get("execution_time", wall_times[-1])))

    # Interpolate engine dense solution onto hourly grid `0, 3600, ..., 1335600` for comparison
    t_eng = np.asarray(res_last["times"], dtype=np.float64)
    P_eng = np.asarray(res_last["pressures"], dtype=np.float64)  # (N, T_eng)
    m_eng = np.asarray(res_last["mass_flows"], dtype=np.float64)  # (N-1, T_eng)

    t_hourly = np.linspace(0.0, float(cfg["t_end"]), int(round(float(cfg["t_end"]) / 3600.0)) + 1)
    P_hourly = np.vstack([np.interp(t_hourly, t_eng, P_eng[i]) for i in range(P_eng.shape[0])]).T
    m_hourly = np.vstack([np.interp(t_hourly, t_eng, m_eng[j]) for j in range(m_eng.shape[0])]).T

    return {
        "total_wall_s": float(np.median(wall_times)),
        "ode_wall_s": float(np.median(ode_times)),
        "postproc_wall_s": float(max(0.0, np.median(wall_times) - np.median(ode_times))),
        "n_steps": int(res_last["n_steps"]),
        "t_hourly": t_hourly,
        "P_hourly": P_hourly,
        "m_hourly": m_hourly,
        "line_pack_init_tonnes": float(res_last["line_pack"][0] / 1000.0),
        "line_pack_final_tonnes": float(res_last["line_pack"][-1] / 1000.0),
        "min_outlet_pressure_barg": float(np.min(P_eng[-1]) / 1e5 - 1.01325),
        "max_inlet_pressure_barg": float(np.max(P_eng[0]) / 1e5 - 1.01325),
    }


def run_simulation_config_benchmark(
    output_dir: str | Path,
    batch_sizes: List[int] | None = None,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete `configs/simulation_config.json` (371h / 15.46-day, N=40)
    performance and accuracy suite across CPU and GPU backends.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    env = get_compute_environment()
    avail_backends = list_available_gpu_backends()
    has_cuda = "torch_cuda" in avail_backends
    has_jax_gpu = "jax_gpu" in avail_backends
    has_any_gpu = has_cuda or has_jax_gpu

    assets = load_shipped_kelvin_pvt_and_survey()
    cfg = assets["cfg"]
    rtol = float(cfg["rtol"])
    atol = float(cfg["atol"])
    max_step = float(cfg["max_step"])
    t_end = float(cfg["t_end"])
    sim_hours = t_end / 3600.0
    sim_days = sim_hours / 24.0

    print("=" * 84)
    print(f" PipeTwin-450 `simulation_config.json` PERFORMANCE BENCHMARK ({sim_hours:.0f}h / {sim_days:.2f}d, N={cfg['n_nodes']}) ")
    print("=" * 84)
    print(f"Compute Environment: CPU={env['cpu_count_logical']} cores | Backends={avail_backends}")
    if env.get("torch_cuda_available"):
        print(
            f"  PyTorch CUDA GPU : {env.get('torch_device_name')} "
            f"({env.get('torch_vram_gb')} GB VRAM, CC {env.get('torch_compute_capability')})"
        )
    if env.get("jax_available"):
        print(
            f"  JAX XLA Backend  : {env.get('jax_default_backend')} | "
            f"Devices={env.get('jax_devices')}"
        )

    # 1. Build exact `simulation_config` case + tight DOP853 reference + unmodified Engine run
    case = build_simulation_config_case(dt_out=3600.0)
    case_24h_prof = build_simulation_config_case(t_end=86400.0, dt_out=3600.0)
    print("\n[1/4] Running unmodified 371h `engine.run_pipeline_simulation` + 24h stage profiler + tight DOP853 reference...")
    engine_res = _run_exact_engine_simulation_config(repeats=1)
    prof_res = profile_baseline_engine(case_24h_prof, repeats=1)
    ref_sol = solve_scipy(case, method="DOP853", rtol=1e-9, atol=1e-11, max_step=14.0, use_fast_rhs=True)

    baseline_total_s = engine_res["total_wall_s"]
    baseline_ode_s = engine_res["ode_wall_s"]
    eng_vs_ref = compute_accuracy_metrics(
        engine_res["P_hourly"], engine_res["m_hourly"], ref_sol["P"], ref_sol["m"]
    )
    print(
        f"  -> Unmodified Engine Total: {baseline_total_s*1000:.1f} ms "
        f"(ODE: {baseline_ode_s*1000:.1f} ms, Postproc: {engine_res['postproc_wall_s']*1000:.1f} ms, "
        f"steps={engine_res['n_steps']}, {sim_hours/baseline_total_s:.2f} sim-h/s)"
    )

    # 2. Single-Scenario Method Comparison (`B = 1`, full 371 hours)
    print("\n[2/4] Benchmarking Single-Scenario Solvers (`B = 1`, 371h = 1,335,600 s)...")
    single_rows: List[Dict[str, Any]] = []

    def _record_single(
        label: str,
        category: str,
        wall_s: float,
        warmup_s: float,
        n_steps: int,
        n_fev: int,
        P_arr: np.ndarray,
        m_arr: np.ndarray,
    ) -> None:
        acc_ref = compute_accuracy_metrics(P_arr, m_arr, ref_sol["P"], ref_sol["m"])
        acc_eng = compute_accuracy_metrics(
            P_arr, m_arr, engine_res["P_hourly"], engine_res["m_hourly"]
        )
        row = {
            "solver": label,
            "category": category,
            "wall_ms": round(wall_s * 1000.0, 2),
            "warmup_ms": round(warmup_s * 1000.0, 2),
            "sim_hours_per_s": round(sim_hours / max(wall_s, 1e-12), 2),
            "sim_days_per_s": round(sim_days / max(wall_s, 1e-12), 2),
            "speedup_vs_engine_total": round(baseline_total_s / max(wall_s, 1e-12), 2),
            "speedup_vs_engine_ode": round(baseline_ode_s / max(wall_s, 1e-12), 2),
            "n_steps": int(n_steps),
            "n_rhs_evals": int(n_fev),
            "max_err_vs_ref_Pa": round(acc_ref["max_pressure_err_Pa"], 4),
            "rmse_vs_ref_Pa": round(acc_ref["rmse_pressure_Pa"], 4),
            "max_flow_err_kg_s": round(acc_ref["max_flow_err_kg_s"], 6),
            "max_diff_vs_engine_Pa": round(acc_eng["max_pressure_err_Pa"], 4),
        }
        single_rows.append(row)
        print(
            f"  {label:<38s} | {row['wall_ms']:9.2f} ms | "
            f"{row['speedup_vs_engine_total']:6.2f}x | {row['sim_hours_per_s']:8.1f} h/s | "
            f"max_dP(ref)={row['max_err_vs_ref_Pa']:.3f} Pa"
        )

    _record_single(
        "Engine_Full_Config_Path (RK45+Post)",
        "Baseline_CPU",
        baseline_total_s,
        0.0,
        engine_res["n_steps"],
        engine_res["n_steps"] * 6,
        engine_res["P_hourly"],
        engine_res["m_hourly"],
    )
    _record_single(
        "Engine_ODE_Only (SciPy_RK45_PyRHS)",
        "Baseline_CPU",
        baseline_ode_s,
        0.0,
        engine_res["n_steps"],
        engine_res["n_steps"] * 6,
        engine_res["P_hourly"],
        engine_res["m_hourly"],
    )

    for meth in ("RK45", "BDF", "Radau"):
        s_fast = solve_scipy(case, method=meth, rtol=rtol, atol=atol, max_step=max_step if meth == "RK45" else 3600.0, use_fast_rhs=True)
        _record_single(
            f"SciPy_{meth}_FusedNumbaRHS",
            "Optimized_CPU",
            s_fast["solve_wall_s"],
            s_fast["compile_warmup_s"],
            s_fast["n_steps"],
            s_fast["n_rhs_evals"],
            s_fast["P"],
            s_fast["m"],
        )

    nb_rk45 = solve_numba_rk45(case, rtol=rtol, atol=atol, max_step=max_step)
    # Run once more after warmup for steady median timing
    nb_rk45_warm = solve_numba_rk45(case, rtol=rtol, atol=atol, max_step=max_step)
    _record_single(
        "Numba_Fused_RK45 (rtol=1e-5)",
        "Optimized_CPU",
        nb_rk45_warm["solve_wall_s"],
        nb_rk45["compile_warmup_s"],
        nb_rk45_warm["n_steps"],
        nb_rk45_warm["n_rhs_evals"],
        nb_rk45_warm["P"],
        nb_rk45_warm["m"],
    )

    for dt_rk4 in (14.0, 5.0):
        nb_rk4 = solve_numba_rk4(case, dt=dt_rk4)
        nb_rk4_w = solve_numba_rk4(case, dt=dt_rk4)
        _record_single(
            f"Numba_Fused_RK4 (dt={dt_rk4:.0f}s)",
            "Optimized_CPU",
            nb_rk4_w["solve_wall_s"],
            nb_rk4["compile_warmup_s"],
            nb_rk4_w["n_steps"],
            nb_rk4_w["n_rhs_evals"],
            nb_rk4_w["P"],
            nb_rk4_w["m"],
        )

    # Single-scenario GPU runs (B=1) to expose host-launch latency vs XLA-fused regime
    # Note: Eager PyTorch RK45 over ~95,400 steps is skipped because Python-level CUDA
    # kernel launch overhead (~2.5 ms/step) takes >4 min at B=1 without XLA loop fusion.
    b1_batch = case_to_batch(case)
    if has_cuda:
        for b_id, dtype, gauge, dt_val, integ, tag in [
            ("torch_cuda_compiled", "float64", False, 14.0, "rk4", "Torch_CUDA_Compiled_RK4_f64 (dt=14s)"),
            ("torch_cuda_compiled", "float32", True, 14.0, "rk4", "Torch_CUDA_Compiled_RK4_f32_gauge (dt=14s)"),
        ]:
            try:
                r = solve_batched(
                    b1_batch,
                    backend=b_id,
                    integrator=integ,
                    dt=dt_val,
                    rtol=rtol,
                    atol=atol,
                    max_step=max_step,
                    dtype=dtype,
                    use_gauge_state=gauge,
                    warmup=True,
                )
                _record_single(
                    tag,
                    "GPU_Single_B1",
                    r["solve_wall_s"],
                    r["compile_warmup_s"],
                    r["n_steps"],
                    r["n_rhs_evals"],
                    r["P"][0],
                    r["m"][0],
                )
            except Exception as exc:
                print(f"  [SKIP] {tag}: {exc}")

    if has_jax_gpu:
        for dtype, gauge, dt_val, integ, tag in [
            ("float64", False, 14.0, "rk4", "JAX_GPU_XLA_Scan_RK4_f64 (dt=14s)"),
            ("float32", True, 14.0, "rk4", "JAX_GPU_XLA_Scan_RK4_f32_gauge (dt=14s)"),
            ("float32", False, 14.0, "rk4", "JAX_GPU_XLA_Scan_RK4_f32_raw (dt=14s)"),
            ("float64", False, 14.0, "rk45", "JAX_GPU_XLA_Scan_RK45_f64 (rtol=1e-5)"),
        ]:
            try:
                r = solve_batched(
                    b1_batch,
                    backend="jax_gpu",
                    integrator=integ,
                    dt=dt_val,
                    rtol=rtol,
                    atol=atol,
                    max_step=max_step,
                    dtype=dtype,
                    use_gauge_state=gauge,
                    warmup=True,
                )
                _record_single(
                    tag,
                    "GPU_Single_B1",
                    r["solve_wall_s"],
                    r["compile_warmup_s"],
                    r["n_steps"],
                    r["n_rhs_evals"],
                    r["P"][0],
                    r["m"][0],
                )
            except Exception as exc:
                print(f"  [SKIP] {tag}: {exc}")

    # 3. Full 371-Hour Ensemble Batch Vectorization Scaling (`B = 1 .. 2048`)
    if batch_sizes is None:
        batch_sizes = [1, 4, 16, 64, 256, 1024, 2048] if has_any_gpu else [1, 4, 16, 64]

    print(f"\n[3/4] Benchmarking Full 371-Hour Batch Vectorization Scaling B={batch_sizes}...")
    batch_rows: List[Dict[str, Any]] = []

    for B in batch_sizes:
        b_dict = build_simulation_config_batch(batch_size=B, dt_out=3600.0, seed=42)
        seq_baseline_est_s = B * baseline_total_s

        def _rec_batch(
            solver_name: str,
            wall_s: float,
            warmup_s: float,
            P0: np.ndarray,
            m0: np.ndarray,
            extrapolated: bool = False,
        ) -> None:
            acc0 = compute_accuracy_metrics(P0, m0, ref_sol["P"], ref_sol["m"])
            scen_per_s = B / max(wall_s, 1e-12)
            row = {
                "batch_size": int(B),
                "solver": solver_name,
                "extrapolated": bool(extrapolated),
                "wall_s": round(wall_s, 4),
                "warmup_s": round(warmup_s, 4),
                "scenarios_per_s": round(scen_per_s, 3),
                "sim_hours_per_s": round(scen_per_s * sim_hours, 1),
                "sim_years_per_min": round((scen_per_s * sim_hours * 60.0) / 8760.0, 2),
                "speedup_vs_seq_engine": round(seq_baseline_est_s / max(wall_s, 1e-12), 2),
                "item0_max_err_Pa": round(acc0["max_pressure_err_Pa"], 4),
                "item0_rmse_Pa": round(acc0["rmse_pressure_Pa"], 4),
            }
            batch_rows.append(row)
            tag_ex = " (est)" if extrapolated else ""
            print(
                f"  B={B:4d} | {solver_name:<36s} | {wall_s:8.3f} s{tag_ex} | "
                f"{row['scenarios_per_s']:8.2f} scen/s | {row['speedup_vs_seq_engine']:7.1f}x | "
                f"dP0={row['item0_max_err_Pa']:.3f} Pa"
            )

        # Baseline sequential reference
        _rec_batch(
            "Sequential_Engine_Baseline",
            seq_baseline_est_s,
            0.0,
            engine_res["P_hourly"],
            engine_res["m_hourly"],
            extrapolated=(B > 1),
        )

        # Multi-core CPU Numba prange (run up to B=256 so Colab doesn't spend minutes on CPU at B=2048)
        if B <= 256:
            r_nb45 = solve_numba_batch_rk45_prange(b_dict, rtol=rtol, atol=atol, max_step=max_step)
            _rec_batch("CPU_Numba_prange_RK45_f64", r_nb45["solve_wall_s"], r_nb45["compile_warmup_s"], r_nb45["P"][0], r_nb45["m"][0])

            r_nb4 = solve_numba_batch_prange(b_dict, dt=14.0)
            _rec_batch("CPU_Numba_prange_RK4_dt14_f64", r_nb4["solve_wall_s"], r_nb4["compile_warmup_s"], r_nb4["P"][0], r_nb4["m"][0])

        # PyTorch CUDA GPU (compiled only, skipping small B<64 where Python launch dominates 95k steps)
        if has_cuda and B >= 64:
            for b_id, dtype, gauge, label in [
                ("torch_cuda_compiled", "float32", True, "GPU_Torch_Compiled_RK4_dt14_f32_gauge"),
                ("torch_cuda_compiled", "float64", False, "GPU_Torch_Compiled_RK4_dt14_f64"),
            ]:
                try:
                    r_tc = solve_batched(
                        b_dict,
                        backend=b_id,
                        integrator="rk4",
                        dt=14.0,
                        dtype=dtype,
                        use_gauge_state=gauge,
                        warmup=True,
                    )
                    _rec_batch(label, r_tc["solve_wall_s"], r_tc["compile_warmup_s"], r_tc["P"][0], r_tc["m"][0])
                except Exception as exc:
                    print(f"  [SKIP] B={B} {label}: {exc}")

        # JAX XLA GPU (`vmap + lax.scan` zero-host-overhead fused rollout)
        if has_jax_gpu:
            for dtype, gauge, integ, label in [
                ("float32", True, "rk4", "GPU_JAX_XLA_Scan_RK4_dt14_f32_gauge"),
                ("float64", False, "rk4", "GPU_JAX_XLA_Scan_RK4_dt14_f64"),
            ]:
                try:
                    r_jx = solve_batched(
                        b_dict,
                        backend="jax_gpu",
                        integrator=integ,
                        dt=14.0,
                        rtol=rtol,
                        atol=atol,
                        max_step=max_step,
                        dtype=dtype,
                        use_gauge_state=gauge,
                        warmup=True,
                    )
                    _rec_batch(label, r_jx["solve_wall_s"], r_jx["compile_warmup_s"], r_jx["P"][0], r_jx["m"][0])
                except Exception as exc:
                    print(f"  [SKIP] B={B} {label}: {exc}")

            if B <= 512:
                try:
                    r_jx45 = solve_batched(
                        b_dict,
                        backend="jax_gpu",
                        integrator="rk45",
                        dt=14.0,
                        rtol=rtol,
                        atol=atol,
                        max_step=max_step,
                        dtype="float64",
                        use_gauge_state=False,
                        warmup=True,
                    )
                    _rec_batch("GPU_JAX_XLA_Scan_RK45_f64", r_jx45["solve_wall_s"], r_jx45["compile_warmup_s"], r_jx45["P"][0], r_jx45["m"][0])
                except Exception as exc:
                    print(f"  [SKIP] B={B} GPU_JAX_XLA_Scan_RK45_f64: {exc}")

    # 4. Float64 vs Raw Float32 vs Gauge-Conditioned Float32 Precision Margin
    prec_backend = "jax_gpu" if has_jax_gpu else ("torch_cuda" if has_cuda else "numpy_batched")
    prec_case = case if has_any_gpu else case_24h_prof
    prec_ref = ref_sol if has_any_gpu else solve_scipy(prec_case, method="DOP853", rtol=1e-9, atol=1e-11, max_step=14.0, use_fast_rhs=True)
    prec_b1 = case_to_batch(prec_case)
    print(f"\n[4/4] Evaluating {prec_case.t_end/3600:.0f}-Hour Precision Margin ({prec_backend}: Float64 vs Raw Float32 vs Gauge Float32)...")
    prec_rows: List[Dict[str, Any]] = []
    for dtype, gauge, label in [
        ("float64", False, f"{prec_backend}_float64_exact"),
        ("float32", False, f"{prec_backend}_float32_raw"),
        ("float32", True, f"{prec_backend}_float32_gauge_P_minus_6.5MPa"),
    ]:
        rp = solve_batched(
            prec_b1,
            backend=prec_backend,
            integrator="rk4",
            dt=14.0,
            dtype=dtype,
            use_gauge_state=gauge,
            warmup=True,
        )
        acc = compute_accuracy_metrics(rp["P"][0], rp["m"][0], prec_ref["P"], prec_ref["m"])
        prec_rows.append(
            {
                "mode": label,
                "dtype": dtype,
                "use_gauge_state": gauge,
                "wall_ms": round(rp["solve_wall_s"] * 1000.0, 2),
                "max_pressure_err_Pa": round(acc["max_pressure_err_Pa"], 4),
                "rmse_pressure_Pa": round(acc["rmse_pressure_Pa"], 4),
                "max_pressure_err_mbar": round(acc["max_pressure_err_mbar"], 5),
                "max_flow_err_kg_s": round(acc["max_flow_err_kg_s"], 6),
            }
        )
        print(
            f"  {label:<42s} | {rp['solve_wall_s']*1000:8.2f} ms | "
            f"max_dP={acc['max_pressure_err_Pa']:8.4f} Pa | rmse_dP={acc['rmse_pressure_Pa']:8.4f} Pa"
        )

    summary: Dict[str, Any] = {
        "config_workload": {
            "config_file": "configs/simulation_config.json",
            "n_nodes": int(cfg["n_nodes"]),
            "diameter_m": float(cfg["diameter"]),
            "roughness_m": float(cfg["roughness"]),
            "length_m": float(assets["length"]),
            "t_end_s": t_end,
            "duration_hours": sim_hours,
            "duration_days": round(sim_days, 4),
            "rtol": rtol,
            "atol": atol,
            "max_step_s": max_step,
            "kc_multiplier": float(cfg.get("kc_multiplier", 1.0)),
            "drift_info": cfg.get("drift_info"),
            "line_pack_init_tonnes": round(engine_res["line_pack_init_tonnes"], 2),
            "line_pack_final_tonnes": round(engine_res["line_pack_final_tonnes"], 2),
            "min_outlet_pressure_barg": round(engine_res["min_outlet_pressure_barg"], 3),
            "max_inlet_pressure_barg": round(engine_res["max_inlet_pressure_barg"], 3),
            "engine_vs_dop853_max_Pa": round(eng_vs_ref["max_pressure_err_Pa"], 4),
        },
        "compute_environment": env,
        "available_backends": avail_backends,
        "stage_profile": prof_res,
        "single_scenario_371h": single_rows,
        "batch_scaling_371h": batch_rows,
        "precision_371h": prec_rows,
    }

    pd.DataFrame(single_rows).to_csv(out_path / "sim_config_single_371h.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(out_path / "sim_config_batch_371h.csv", index=False)
    pd.DataFrame(prec_rows).to_csv(out_path / "sim_config_precision_371h.csv", index=False)
    with (out_path / "sim_config_perf_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if make_plots:
        _plot_sim_config_results(summary, out_path)

    print(f"\nSaved complete `simulation_config` benchmark artifacts to: {out_path}")
    return summary


def _plot_sim_config_results(summary: Dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df_s = pd.DataFrame(summary["single_scenario_371h"])
    df_b = pd.DataFrame(summary["batch_scaling_371h"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=160)

    # Panel 1: Single-scenario 371h speedup
    df_s_sorted = df_s.sort_values("speedup_vs_engine_total", ascending=True)
    colors = [
        "#64748b" if c == "Baseline_CPU" else ("#2563eb" if c == "Optimized_CPU" else "#10b981")
        for c in df_s_sorted["category"]
    ]
    axes[0].barh(df_s_sorted["solver"], df_s_sorted["speedup_vs_engine_total"], color=colors)
    axes[0].set_xlabel("Speedup vs. Unmodified Engine (`B=1`, 371h)")
    axes[0].set_title("371-Hour `simulation_config.json` Single-Run Speedup")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Batch throughput scaling (scenarios/s for 371-hour trajectories)
    for solver_name, grp in df_b[~df_b["extrapolated"]].groupby("solver"):
        axes[1].plot(
            grp["batch_size"],
            grp["sim_hours_per_s"],
            marker="o",
            linewidth=2.0,
            label=solver_name,
        )
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Batch Size B (Concurrent 371h Trajectories)")
    axes[1].set_ylabel("Throughput [Simulated Pipeline-Hours / second]")
    axes[1].set_title("371-Hour Ensemble Throughput Scaling (`simulation_config`)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="best")

    plt.tight_layout()
    plt.savefig(out_path / "sim_config_perf_charts.png", bbox_inches="tight")
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 371h `configs/simulation_config.json` performance benchmark."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/sim_config_perf",
        help="Directory to write JSON/CSV/PNG results.",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="",
        help="Optional comma-separated batch sizes (e.g. '1,16,64,256,1024,2048').",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate summary PNG charts.",
    )
    args = parser.parse_args()
    b_sizes = (
        [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        if args.batch_sizes.strip()
        else None
    )
    run_simulation_config_benchmark(
        output_dir=args.output_dir,
        batch_sizes=b_sizes,
        make_plots=args.plot,
    )


if __name__ == "__main__":
    main()

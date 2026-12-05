"""
Fast (<15s) unit, numerical-parity, CLI, and Colab-notebook AST validation
suite for the `benchmarks/` CPU & GPU solver benchmarking subsystem.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.common import (
    PRESET_NAMES,
    REPO_ROOT,
    BenchmarkCase,
    build_benchmark_batch,
    build_benchmark_case,
    case_to_batch,
    compute_accuracy_metrics,
    compute_cfl_safe_dt,
    compute_reference_solution,
    extract_case_from_batch,
)
from benchmarks.cpu_profiling import profile_baseline_engine
from benchmarks.cpu_solvers import (
    build_sparse_jacobian_structure,
    fused_pvt_lookup_1d,
    solve_numba_batch_prange,
    solve_numba_batch_rk45_prange,
    solve_numba_rk4,
    solve_numba_rk45,
    solve_scipy,
)
from benchmarks.gpu_solvers import (
    JAX_AVAILABLE,
    P_REF_GAUGE_PA,
    TORCH_AVAILABLE,
    NumpyBatchedSolver,
    fused_bilinear_pvt_batch,
    get_compute_environment,
    haaland_friction_batch,
    interp_schedule_batch,
    list_available_gpu_backends,
    solve_batched,
)
from benchmarks.run_benchmarks import main as run_benchmarks_main
from engine.simulation import build_staggered_jacobian_sparsity


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module", autouse=True)
def verify_simulation_config_immutable():
    """Ensure no benchmark helper, solver, or CLI run mutates configs/simulation_config.json."""
    cfg_path = REPO_ROOT / "configs" / "simulation_config.json"
    before = _sha256(cfg_path)
    yield
    after = _sha256(cfg_path)
    assert before == after, "configs/simulation_config.json was mutated during benchmark tests!"


@pytest.fixture(scope="module")
def short_abrupt_case() -> BenchmarkCase:
    return build_benchmark_case(
        preset="abrupt_demand", n_nodes=15, t_end=900.0, dt_out=60.0
    )


@pytest.fixture(scope="module")
def short_abrupt_ref(short_abrupt_case: BenchmarkCase) -> dict:
    return compute_reference_solution(short_abrupt_case, rtol=1e-9, atol=1e-11)


# ==============================================================================
# 1. BenchmarkCase, Batch Builder & Reference Utilities
# ==============================================================================


class TestBenchmarkCommon:
    def test_all_presets_and_roundtrip(self):
        for preset in PRESET_NAMES:
            case = build_benchmark_case(
                preset=preset, n_nodes=15, t_end=600.0, dt_out=60.0
            )
            assert case.name == preset
            assert case.P_init.shape == (15,)
            assert case.m_init.shape == (14,)
            assert case.dz.shape == (14,)
            assert case.f_shape.shape == (15,)
            assert np.all(np.isfinite(case.P_init))
            assert compute_cfl_safe_dt(case) > 0.0

        b1 = case_to_batch(case)
        recovered = extract_case_from_batch(b1, 0)
        np.testing.assert_allclose(recovered.P_init, case.P_init, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(recovered.m_init, case.m_init, rtol=0.0, atol=1e-12)

    def test_build_benchmark_batch_diversity_and_bounds(self):
        batch = build_benchmark_batch(
            batch_size=4, n_nodes=17, t_end=1200.0, dt_out=60.0, seed=42
        )
        assert batch["P_init"].shape == (4, 17)
        assert batch["m_init"].shape == (4, 16)
        assert batch["m_in_sched"].shape == (4, 7)
        assert batch["m_out_sched"].shape == (4, 7)
        assert np.all((batch["m_out_sched"] >= 65.0) & (batch["m_out_sched"] <= 135.0))
        # Inlet pressures lie in [68, 74] barg converted to Pa abs
        p_in_barg = (batch["P_init"][:, 0] - 1.01325e5) / 1e5
        assert np.all((p_in_barg >= 68.0 - 1e-6) & (p_in_barg <= 74.0 + 1e-6))
        # Scenarios are distinct
        assert not np.allclose(batch["P_init"][0], batch["P_init"][1])


# ==============================================================================
# 2. Baseline Engine Cost Profiler
# ==============================================================================


class TestCpuProfiling:
    def test_profile_baseline_engine_stages(self):
        case = build_benchmark_case(
            preset="abrupt_demand", n_nodes=15, t_end=600.0, dt_out=60.0
        )
        prof = profile_baseline_engine(case, repeats=1)
        assert prof["baseline_total_ms"] > 0.0
        assert prof["n_steps"] >= 2
        assert prof["n_rhs_evals"] > prof["n_steps"]
        assert len(prof["stages"]) == 8
        total_share = sum(s["share_pct"] for s in prof["stages"])
        assert total_share == pytest.approx(100.0, abs=1e-3)
        assert prof["optimization_margins"]["theoretical_single_core_speedup_x"] > 1.0


# ==============================================================================
# 3. CPU Solvers (SciPy Explicit/Implicit + Fused Numba Single & prange Batch)
# ==============================================================================


class TestCpuSolvers:
    def test_sparse_jacobian_and_fused_pvt_parity(self, short_abrupt_case: BenchmarkCase):
        N = short_abrupt_case.n_nodes
        J_bench = build_sparse_jacobian_structure(N)
        J_eng = build_staggered_jacobian_sparsity(N)
        assert J_bench.shape == (2 * N - 1, 2 * N - 1)
        assert J_bench.nnz == 6 * N - 5
        assert (J_bench != J_eng).nnz == 0

        comps = short_abrupt_case.build_engine_components()
        T_test = short_abrupt_case.T_in_sched[0] + short_abrupt_case.f_shape * (
            short_abrupt_case.T_out_sched[0] - short_abrupt_case.T_in_sched[0]
        )
        out_rho = np.empty(N, dtype=np.float64)
        out_drho = np.empty(N, dtype=np.float64)
        out_mu = np.empty(N, dtype=np.float64)
        fused_pvt_lookup_1d(
            short_abrupt_case.P_init,
            T_test,
            short_abrupt_case.P_min,
            short_abrupt_case.dP,
            short_abrupt_case.nP,
            short_abrupt_case.T_min,
            short_abrupt_case.dT,
            short_abrupt_case.nT,
            short_abrupt_case.rho_grid,
            short_abrupt_case.drho_dp_grid,
            short_abrupt_case.mu_grid,
            out_rho,
            out_drho,
            out_mu,
        )
        np.testing.assert_allclose(
            out_rho, comps["rho_func"](short_abrupt_case.P_init, T_test), rtol=1e-13
        )
        np.testing.assert_allclose(
            out_drho, comps["drho_dp_func"](short_abrupt_case.P_init, T_test), rtol=1e-13
        )
        np.testing.assert_allclose(
            out_mu, comps["mu_func"](short_abrupt_case.P_init, T_test), rtol=1e-13
        )

    def test_scipy_and_fused_numba_accuracy_vs_reference(
        self, short_abrupt_case: BenchmarkCase, short_abrupt_ref: dict
    ):
        rk45_base = solve_scipy(short_abrupt_case, method="RK45", use_fast_rhs=False)
        rk45_fast = solve_scipy(short_abrupt_case, method="RK45", use_fast_rhs=True)
        bdf_sparse = solve_scipy(
            short_abrupt_case,
            method="BDF",
            rtol=1e-5,
            atol=1e-7,
            max_step=14.0,
            use_fast_rhs=True,
        )
        nb_rk45 = solve_numba_rk45(short_abrupt_case)
        nb_rk4 = solve_numba_rk4(short_abrupt_case, dt=5.0)

        # Machine-precision parity between engine RHS and compiled fast RHS
        np.testing.assert_allclose(rk45_fast["P"], rk45_base["P"], rtol=0.0, atol=1e-6)

        for res, tol_pa, tol_flow in (
            (rk45_base, 10.0, 0.05),
            (nb_rk45, 10.0, 0.05),
            (nb_rk4, 5.0, 0.05),
            (bdf_sparse, 150.0, 0.5),
        ):
            acc = compute_accuracy_metrics(
                res["P"], res["m"], short_abrupt_ref["P"], short_abrupt_ref["m"]
            )
            assert acc["max_pressure_err_Pa"] < tol_pa
            assert acc["max_flow_err_kg_s"] < tol_flow

    def test_numba_prange_batch_solvers_match_single_trajectory(self):
        batch = build_benchmark_batch(
            batch_size=3, n_nodes=17, t_end=900.0, dt_out=60.0, seed=7
        )
        res_b_rk4 = solve_numba_batch_prange(batch, dt=5.0)
        res_b_rk45 = solve_numba_batch_rk45_prange(batch)
        assert res_b_rk4["P"].shape == (3, 16, 17)
        assert res_b_rk45["P"].shape == (3, 16, 17)

        for idx in range(3):
            c_i = extract_case_from_batch(batch, idx)
            s_rk4 = solve_numba_rk4(c_i, dt=5.0)
            s_rk45 = solve_numba_rk45(c_i)
            np.testing.assert_allclose(res_b_rk4["P"][idx], s_rk4["P"], atol=1e-9)
            np.testing.assert_allclose(res_b_rk45["P"][idx], s_rk45["P"], atol=1e-9)


# ==============================================================================
# 4. Batched Tensor Solvers (`NumpyBatchedSolver`, Float32 Gauge Conditioning, Torch/JAX)
# ==============================================================================


class TestGpuAndBatchedSolvers:
    def test_environment_and_batched_primitives(self, short_abrupt_case: BenchmarkCase):
        env = get_compute_environment()
        backends = list_available_gpu_backends()
        assert "numpy_batched" in backends
        assert env["cpu_count_logical"] >= 1

        # Schedule clamping & linear midpoint check
        sched_t = np.array([0.0, 100.0, 200.0])
        y_sched = np.array([[10.0, 20.0, 40.0], [5.0, 15.0, 25.0]])
        np.testing.assert_allclose(
            interp_schedule_batch(50.0, sched_t, y_sched), np.array([15.0, 10.0])
        )
        np.testing.assert_allclose(
            interp_schedule_batch(-10.0, sched_t, y_sched), np.array([10.0, 5.0])
        )
        np.testing.assert_allclose(
            interp_schedule_batch(999.0, sched_t, y_sched), np.array([40.0, 25.0])
        )

        # Haaland friction branches: Re=0 -> 0, Re=1000 (laminar) -> 64/1000 = 0.064, Re>>2300 -> turbulent
        rho = np.array([[55.0, 55.0, 55.0]])
        mu = np.array([[1.2e-5, 1.2e-5, 1.2e-5]])
        area = 1.0
        diam = 1.0
        m_lam = 1000.0 * mu[0, 1] * area / diam
        m_test = np.array([[0.0, m_lam, 120.0]])
        f_out = haaland_friction_batch(m_test, rho, mu, area, diam, 7.47e-5)
        assert f_out[0, 0] == 0.0
        assert f_out[0, 1] == pytest.approx(0.064, rel=1e-6)
        assert 0.005 < f_out[0, 2] < 0.03

        # Fused bilinear PVT with gauge offset matches unshifted lookup
        P_abs = short_abrupt_case.P_init[None, :]
        T_abs = np.full_like(P_abs, 300.0)
        r0, dr0, m0 = fused_bilinear_pvt_batch(
            P_abs,
            T_abs,
            short_abrupt_case.P_min,
            short_abrupt_case.dP,
            short_abrupt_case.nP,
            short_abrupt_case.T_min,
            short_abrupt_case.dT,
            short_abrupt_case.nT,
            short_abrupt_case.rho_grid,
            short_abrupt_case.drho_dp_grid,
            short_abrupt_case.mu_grid,
            p_offset=0.0,
        )
        r1, dr1, m1 = fused_bilinear_pvt_batch(
            P_abs - P_REF_GAUGE_PA,
            T_abs,
            short_abrupt_case.P_min,
            short_abrupt_case.dP,
            short_abrupt_case.nP,
            short_abrupt_case.T_min,
            short_abrupt_case.dT,
            short_abrupt_case.nT,
            short_abrupt_case.rho_grid,
            short_abrupt_case.drho_dp_grid,
            short_abrupt_case.mu_grid,
            p_offset=P_REF_GAUGE_PA,
        )
        np.testing.assert_allclose(r0, r1, rtol=1e-14)
        np.testing.assert_allclose(dr0, dr1, rtol=1e-14)
        np.testing.assert_allclose(m0, m1, rtol=1e-14)

    def test_numpy_batched_rk4_rk45_and_gauge_float32_precision(
        self, short_abrupt_case: BenchmarkCase, short_abrupt_ref: dict
    ):
        res_rk4_f64 = solve_batched(
            short_abrupt_case,
            backend="numpy_batched",
            integrator="rk4",
            dt=5.0,
            dtype="float64",
        )
        res_rk45_f64 = solve_batched(
            short_abrupt_case,
            backend="numpy_batched",
            integrator="rk45",
            dtype="float64",
        )
        acc_rk4 = compute_accuracy_metrics(
            res_rk4_f64["P"], res_rk4_f64["m"], short_abrupt_ref["P"], short_abrupt_ref["m"]
        )
        acc_rk45 = compute_accuracy_metrics(
            res_rk45_f64["P"],
            res_rk45_f64["m"],
            short_abrupt_ref["P"],
            short_abrupt_ref["m"],
        )
        assert acc_rk4["max_pressure_err_Pa"] < 5.0
        assert acc_rk45["max_pressure_err_Pa"] < 15.0

        # Float32 raw vs Float32 gauge-conditioned (`P - 6.5e6 Pa`)
        res_f32_raw = NumpyBatchedSolver(
            short_abrupt_case, dtype="float32", use_gauge_state=False
        ).solve(integrator="rk4", dt=5.0)
        res_f32_gauge = NumpyBatchedSolver(
            short_abrupt_case,
            dtype="float32",
            use_gauge_state=True,
            p_ref=P_REF_GAUGE_PA,
        ).solve(integrator="rk4", dt=5.0)

        err_raw_vs_f64 = float(np.max(np.abs(res_f32_raw["P"] - res_rk4_f64["P"])))
        err_gauge_vs_f64 = float(np.max(np.abs(res_f32_gauge["P"] - res_rk4_f64["P"])))
        assert err_gauge_vs_f64 < 1.0
        assert err_gauge_vs_f64 < 0.25 * err_raw_vs_f64

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed locally (runs on Colab)")
    def test_torch_batched_solver_parity(
        self, short_abrupt_case: BenchmarkCase, short_abrupt_ref: dict
    ):
        import torch

        backends = ["torch_cpu"]
        if torch.cuda.is_available():
            backends.append("torch_cuda")
            if hasattr(torch, "compile"):
                backends.append("torch_cuda_compiled")

        for b_name in backends:
            res_f64 = solve_batched(
                short_abrupt_case, backend=b_name, integrator="rk4", dt=5.0, dtype="float64"
            )
            acc = compute_accuracy_metrics(
                res_f64["P"], res_f64["m"], short_abrupt_ref["P"], short_abrupt_ref["m"]
            )
            assert acc["max_pressure_err_Pa"] < 5.0

            res_f32g = solve_batched(
                short_abrupt_case,
                backend=b_name,
                integrator="rk4",
                dt=5.0,
                dtype="float32",
                use_gauge_state=True,
            )
            acc_g = compute_accuracy_metrics(
                res_f32g["P"], res_f32g["m"], short_abrupt_ref["P"], short_abrupt_ref["m"]
            )
            assert acc_g["max_pressure_err_Pa"] < 5.0

    @pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed locally (runs on Colab)")
    def test_jax_batched_solver_xla_scan_parity(
        self, short_abrupt_case: BenchmarkCase, short_abrupt_ref: dict
    ):
        avail = list_available_gpu_backends()
        for b_name in ("jax_cpu", "jax_gpu"):
            if b_name not in avail:
                continue
            res_f64 = solve_batched(
                short_abrupt_case, backend=b_name, integrator="rk4", dt=5.0, dtype="float64"
            )
            acc = compute_accuracy_metrics(
                res_f64["P"], res_f64["m"], short_abrupt_ref["P"], short_abrupt_ref["m"]
            )
            assert acc["max_pressure_err_Pa"] < 5.0


# ==============================================================================
# 5. CLI End-to-End Quick Mode & Colab Notebook AST / Import Verification
# ==============================================================================


class TestHarnessAndColabNotebook:
    def test_run_benchmarks_cli_quick_mode(self, tmp_path: Path):
        out_dir = tmp_path / "quick_bench_out"
        rc = run_benchmarks_main(
            ["--mode", "quick", "--output-dir", str(out_dir), "--plot", "--quiet"]
        )
        assert rc == 0

        summary_file = out_dir / "benchmark_summary.json"
        report_file = out_dir / "benchmark_report.md"
        assert summary_file.is_file() and summary_file.stat().st_size > 100
        assert report_file.is_file() and report_file.stat().st_size > 100

        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        assert summary["mode"] == "quick"
        for key in (
            "experiment_1_cost_anatomy",
            "experiment_2_grid_scaling",
            "experiment_3_method_comparison",
            "experiment_4_batch_scaling",
            "experiment_5_precision_conditioning",
        ):
            assert key in summary

        for csv_name in (
            "exp1_cost_anatomy.csv",
            "exp2_grid_scaling.csv",
            "exp3_method_comparison.csv",
            "exp4_batch_scaling.csv",
            "exp5_precision_conditioning.csv",
        ):
            p = out_dir / csv_name
            assert p.is_file() and p.stat().st_size > 50

        for png_name in (
            "cost_breakdown.png",
            "grid_scaling.png",
            "method_accuracy_speed.png",
            "batch_throughput_scaling.png",
        ):
            p = out_dir / png_name
            assert p.is_file() and p.stat().st_size > 1000

    def test_colab_solver_benchmark_notebook_valid_nbformat_and_ast(self):
        nb_path = REPO_ROOT / "archive" / "legacy_scripts" / "colab_solver_benchmark.ipynb"
        assert nb_path.is_file(), "Missing archive/legacy_scripts/colab_solver_benchmark.ipynb"

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        cells = nb.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
        assert len(code_cells) >= 9
        assert len(md_cells) >= 1

        for idx, cell in enumerate(code_cells, start=1):
            raw_lines = cell.get("source", [])
            assert isinstance(raw_lines, list) and len(raw_lines) > 0
            cleaned_lines = [
                ln
                for ln in raw_lines
                if not ln.lstrip().startswith(("!", "%"))
            ]
            src = "".join(cleaned_lines)
            tree = ast.parse(src, filename=f"colab_solver_benchmark_cell_{idx}.py")

            # Verify every `from benchmarks.<submod> import <symbol>` resolves cleanly
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith("benchmarks")
                ):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        assert hasattr(mod, alias.name), (
                            f"Cell {idx} imports missing symbol "
                            f"{node.module}.{alias.name}"
                        )

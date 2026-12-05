"""Unit tests for engine utilities, console summary formatter, and Matplotlib plotting.

Covers:
- engine/utils.py
- engine/summary.py
- engine/plotting.py
"""

import base64
import copy
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from engine.data_structures import (
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
    SimulationConfig,
)
from engine.simulation import run_pipeline_simulation
from engine.summary import print_summary_statistics
from engine.utils import (
    NumpyEncoder,
    encode_logo_to_base64,
    normalize_composition,
    r_squared,
    rmse,
)
from engine import plotting as engine_plotting
from engine.plotting import (
    generate_all_plots,
    plot_boundary_flows,
    plot_boundary_flows_and_temps,
    plot_boundary_temps,
    plot_density_profiles,
    plot_elevation_profile,
    plot_line_pack,
    plot_mass_conservation,
    plot_mass_flow_heatmap,
    plot_mass_flow_profiles,
    plot_pressure_heatmap,
    plot_pressure_profiles,
    plot_pressure_time_series,
    plot_pressure_time_series_interactive_simple,
    plot_temperature_profile,
    plot_viscosity_profiles,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_NPZ = str(
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
ELEVATION_CSV = str(REPO_ROOT / "data" / "elevation_profile.csv")


@pytest.fixture(autouse=True)
def cleanup_matplotlib_figures():
    """Ensure every test starts and finishes with zero open Matplotlib figures."""
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def short_sim_results():
    """Run a fast 12-node, 300s PipeTwin-450 transient simulation for summary & plotting tests."""
    pipe_cfg = PipelineConfig(
        length=450_085.0,
        diameter=1.2192,
        roughness=7.47e-5,
        elevation_change=0.0,
        n_nodes=8,
    )
    fluid_cfg = FluidConfig(name="Multi-Component Mixture")
    op_cfg = OperatingConditions(
        mass_flow=113.3,
        p_inlet=(70.05 + 1.01325) * 1e5,
        p_outlet=(64.77 + 1.01325) * 1e5,
        T_inlet=319.15,
        T_outlet=291.01,
        outlet_trip_pressure=(40.0 + 1.01325) * 1e5,
    )
    sim_cfg = SimulationConfig(t_end=300.0, rtol=1e-4, atol=1e-4, max_step=150.0)
    data_cfg = DataFilesConfig(pvt_lookup_file=SHIPPED_NPZ, elevation_file=ELEVATION_CSV)

    inlet_sched = {
        "times_hr": np.array([0.0, 1e-4]),
        "multipliers": np.array([1.0, 0.85]),
        "transition_time": 150.0,
    }
    outlet_sched = {
        "times_hr": np.array([0.0, 1.0]),
        "multipliers": np.array([1.0, 1.0]),
        "transition_time": 150.0,
    }
    return run_pipeline_simulation(
        pipeline_config=pipe_cfg,
        fluid_config=fluid_cfg,
        operating_cond=op_cfg,
        sim_config=sim_cfg,
        data_files_config=data_cfg,
        inlet_schedule_override=inlet_sched,
        outlet_schedule_override=outlet_sched,
        verbose=False,
    )


# ==============================================================================
# 1. utils.py
# ==============================================================================


class TestUtils:
    def test_r_squared_and_rmse(self):
        y_true = np.array([10.0, 20.0, 30.0, 40.0])
        assert r_squared(y_true, y_true) == pytest.approx(1.0)
        assert rmse(y_true, y_true) == pytest.approx(0.0)

        # Predicting the mean gives R^2 == 0.0
        y_mean = np.full_like(y_true, np.mean(y_true))
        assert r_squared(y_true, y_mean) == pytest.approx(0.0)

        # Constant y_true (ss_tot == 0) safely returns 0.0 without ZeroDivisionError
        y_const = np.array([5.0, 5.0, 5.0])
        assert r_squared(y_const, np.array([5.0, 6.0, 4.0])) == 0.0

        # Known residuals [3.0, -4.0] -> RMSE = sqrt((9 + 16)/2) = sqrt(12.5)
        assert rmse(np.array([0.0, 0.0]), np.array([3.0, -4.0])) == pytest.approx(
            np.sqrt(12.5), rel=1e-12
        )

    def test_normalize_composition(self):
        raw = {"Methane": 95.0, "Ethane": 3.0, "Nitrogen": 2.0, "Neopentane": 0.0}
        norm, total = normalize_composition(raw)

        assert total == pytest.approx(100.0)
        assert "Neopentane" not in norm
        assert sum(norm.values()) == pytest.approx(1.0, rel=1e-12)
        assert norm["Methane"] == pytest.approx(0.95)
        assert norm["Ethane"] == pytest.approx(0.03)
        assert norm["Nitrogen"] == pytest.approx(0.02)

        with pytest.raises(ValueError, match="zero total"):
            normalize_composition({"Methane": 0.0, "Nitrogen": 0.0})

    def test_numpy_encoder_json_roundtrip_and_logo_base64(self, tmp_path):
        payload = {
            "i32": np.int32(42),
            "i64": np.int64(-7),
            "f32": np.float32(3.5),
            "f64": np.float64(7106325.125),
            "arr1d": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            "arr2d": np.array([[1, 2], [3, 4]], dtype=np.int64),
            "ts": datetime(2026, 2, 6, 12, 30, 0),
        }
        encoded = json.dumps(payload, cls=NumpyEncoder)
        decoded = json.loads(encoded)

        assert decoded["i32"] == 42 and isinstance(decoded["i32"], int)
        assert decoded["i64"] == -7
        assert decoded["f32"] == pytest.approx(3.5)
        assert decoded["f64"] == pytest.approx(7106325.125)
        assert decoded["arr1d"] == [1.0, 2.0, 3.0]
        assert decoded["arr2d"] == [[1, 2], [3, 4]]
        assert decoded["ts"] == "2026-02-06T12:30:00"

        with pytest.raises(TypeError):
            json.dumps({"bad": object()}, cls=NumpyEncoder)

        # encode_logo_to_base64 on valid file vs missing file
        png_bytes = b"\x89PNG\r\n\x1a\nfake_png_payload"
        img_file = tmp_path / "logo.png"
        img_file.write_bytes(png_bytes)

        uri = encode_logo_to_base64(str(img_file))
        assert uri is not None and uri.startswith("data:image/png;base64,")
        assert base64.b64decode(uri.split(",", 1)[1]) == png_bytes
        assert encode_logo_to_base64(str(tmp_path / "missing.png")) is None


# ==============================================================================
# 2. summary.py
# ==============================================================================


class TestSummary:
    def test_print_summary_statistics_stdout(self, short_sim_results, capsys):
        # Standard run without simulation_start_datetime
        print_summary_statistics(short_sim_results)
        out = capsys.readouterr().out

        assert "SIMULATION RESULTS SUMMARY" in out
        assert "Pipeline: 450.1 km, 1219 mm" in out
        assert "Steady State (t=0):" in out
        assert "70.05 barg" in out
        assert "64.77 barg" in out
        assert "46.00 °C" in out
        assert "Line Pack Analysis:" in out
        assert "Mass Conservation Statistics:" in out
        assert "Performance:" in out

        # Run with simulation_start_datetime set
        with_dt = dict(short_sim_results)
        with_dt["simulation_start_datetime"] = datetime(2026, 2, 6, 0, 0, 0)
        print_summary_statistics(with_dt)
        out_dt = capsys.readouterr().out
        assert "Simulation Period: 2026-02-06 00:00:00 to 2026-02-06 00:05:00" in out_dt
        assert "Duration: 0.08 hours" in out_dt


# ==============================================================================
# 3. plotting.py
# ==============================================================================


class TestPlotting:
    def test_plot_steady_state_profiles(self, short_sim_results, tmp_path):
        pipe_cfg = short_sim_results["config"]["pipeline"]

        plot_pressure_profiles(short_sim_results, pipe_cfg, snapshot_times=[0.0, 150.0, 300.0])
        plot_mass_flow_profiles(short_sim_results, pipe_cfg, snapshot_times=[0.0, 150.0, 300.0])
        plot_temperature_profile(short_sim_results, pipe_cfg)
        plot_density_profiles(short_sim_results, pipe_cfg, snapshot_times=[0.0, 300.0])
        plot_viscosity_profiles(short_sim_results, pipe_cfg, snapshot_times=[0.0, 300.0])
        plot_elevation_profile(short_sim_results, pipe_cfg)

        fignums = plt.get_fignums()
        assert len(fignums) == 6
        out_png = tmp_path / "spatial_profile_0.png"
        plt.figure(fignums[0]).savefig(out_png, dpi=40)
        assert out_png.is_file() and out_png.stat().st_size > 1_000

        plt.close("all")
        assert plt.get_fignums() == []

    def test_plot_transient_pressure_flow(self, short_sim_results, tmp_path, monkeypatch):
        monkeypatch.setattr(engine_plotting, "_logo_path", lambda: str(tmp_path / "no_logo.png"))
        monkeypatch.setattr(plt, "tight_layout", lambda *a, **kw: None)
        pipe_cfg = short_sim_results["config"]["pipeline"]

        # Standard numeric time-axis plots + heatmaps
        plot_pressure_time_series(short_sim_results, pipe_cfg)
        plot_boundary_flows(short_sim_results)
        plot_boundary_temps(short_sim_results)
        plot_pressure_heatmap(short_sim_results, pipe_cfg)
        plot_mass_flow_heatmap(short_sim_results, pipe_cfg)

        # Datetime + trip_events branch on pressure time series & pressure heatmap
        dt_results = dict(short_sim_results)
        dt_results["simulation_start_datetime"] = datetime(2026, 2, 6, 0, 0, 0)
        dt_results["trip_events"] = [{"time": 150.0}]
        plot_pressure_time_series(dt_results, pipe_cfg)
        plot_pressure_heatmap(dt_results, pipe_cfg)
        plot_boundary_flows_and_temps(dt_results)

        # Interactive widget plot: verify marker add & remove callbacks execute cleanly
        plot_pressure_time_series_interactive_simple(short_sim_results, pipe_cfg)
        fig_inter = plt.gcf()
        handler = fig_inter._widget_time_markers_handler
        handler.add_marker(0.04)
        assert len(handler.markers) == 1
        handler.remove_last_marker(None)
        assert len(handler.markers) == 0

        fignums = plt.get_fignums()
        assert len(fignums) == 10
        out_png = tmp_path / "transient_sample.png"
        plt.figure(fignums[0]).savefig(out_png, dpi=60)
        assert out_png.is_file() and out_png.stat().st_size > 1_000

        plt.close("all")
        assert plt.get_fignums() == []

    def test_plot_linepack_and_mass_balance(self, short_sim_results, tmp_path, monkeypatch):
        monkeypatch.setattr(engine_plotting, "_logo_path", lambda: str(tmp_path / "no_logo.png"))
        plot_line_pack(short_sim_results)
        plot_mass_conservation(short_sim_results)

        # Datetime + missing-conservation-keys fallback branch
        partial_res = copy.copy(short_sim_results)
        partial_res["simulation_start_datetime"] = datetime(2026, 2, 6, 0, 0, 0)
        partial_res["conservation"] = {}
        plot_line_pack(partial_res)
        plot_mass_conservation(partial_res)

        # Empty times array exits gracefully without creating a broken figure
        before_count = len(plt.get_fignums())
        plot_mass_conservation({"times": np.array([]), "conservation": {}})
        assert len(plt.get_fignums()) == before_count

        fignums = plt.get_fignums()
        assert len(fignums) == 4
        out_png = tmp_path / "linepack_mass_0.png"
        plt.figure(fignums[1]).savefig(out_png, dpi=40)
        assert out_png.is_file() and out_png.stat().st_size > 1_000

        plt.close("all")
        assert plt.get_fignums() == []

    def test_generate_all_plots_saves_to_tmp_path(self, short_sim_results, tmp_path, monkeypatch):
        monkeypatch.setattr(engine_plotting, "_logo_path", lambda: str(tmp_path / "no_logo.png"))
        monkeypatch.setattr(plt, "tight_layout", lambda *a, **kw: None)
        show_calls = []
        monkeypatch.setattr(plt, "show", lambda *a, **kw: show_calls.append(True))

        generate_all_plots(short_sim_results)

        assert len(show_calls) == 1
        fignums = plt.get_fignums()
        assert len(fignums) == 13

        for num in (fignums[0], fignums[-1]):
            png_path = tmp_path / f"all_plots_fig_{num:02d}.png"
            plt.figure(num).savefig(png_path, dpi=40)
            assert png_path.is_file() and png_path.stat().st_size > 1_000

        plt.close("all")
        assert plt.get_fignums() == []

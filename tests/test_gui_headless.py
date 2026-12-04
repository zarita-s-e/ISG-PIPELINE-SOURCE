"""
Headless PyQt6 unit and integration tests for `GUI/` (`PipelineSimulatorGUI`,
8 tab mixins, unit conversions, JSON export/import roundtrip, `CompositionDialog`,
and `GUI/threads.py` trip-detection and ramp/boundary-condition helpers).

Safety invariants enforced:
- Uses a single module-scoped `QApplication.instance() or QApplication([])` inside
  a pytest fixture (never unconditionally at import time, preventing `QApplication`
  singleton collisions with `tests/test_gui_manual.py`).
- Verifies `configs/simulation_config.json` mtime and SHA-256 digest remain untouched.
- Writes all exported configs and scratch data exclusively inside `tmp_path`.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
from PyQt6.QtCore import QDateTime, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QMessageBox,
    QTabWidget,
)

from engine.utils import normalize_composition
from GUI.dialogs import CompositionDialog
from GUI.main_window import PipelineSimulatorGUI
from GUI.threads import SimulationThread

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_CONFIG_JSON = REPO_ROOT / "configs" / "simulation_config.json"
SHIPPED_PVT_NPZ = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
SHIPPED_ELEV_CSV = REPO_ROOT / "data" / "BV_x_z.csv"

P_ATM_BAR = 1.01325


def _file_fingerprint(path: Path) -> tuple[int, str]:
    st = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return st.st_mtime_ns, digest


@pytest.fixture(scope="module")
def qapp():
    """Return the process-wide QApplication singleton (creating one if needed)."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="module", autouse=True)
def guard_simulation_config_json():
    """Assert `configs/simulation_config.json` is never modified by any GUI test."""
    before = _file_fingerprint(SIM_CONFIG_JSON)
    yield
    after = _file_fingerprint(SIM_CONFIG_JSON)
    assert after == before, (
        "CRITICAL: configs/simulation_config.json mtime or SHA-256 changed during GUI tests!"
    )


@pytest.fixture
def gui_window(qapp):
    """Instantiate a clean `PipelineSimulatorGUI` and stop timers/close on teardown."""
    before = _file_fingerprint(SIM_CONFIG_JSON)
    win = PipelineSimulatorGUI()
    after = _file_fingerprint(SIM_CONFIG_JSON)
    assert after == before, "Instantiating PipelineSimulatorGUI mutated simulation_config.json!"
    try:
        yield win
    finally:
        if hasattr(win, "status_timer") and win.status_timer is not None:
            win.status_timer.stop()
        win.close()


# ==============================================================================
# 1. Main Window Construction, 8 Tabs & SI Unit Conversion (`get_config_dict`)
# ==============================================================================


def test_gui_construction_all_8_tabs_and_default_widgets(gui_window: PipelineSimulatorGUI):
    """Verify all 8 cooperative mixin tabs and core spinboxes/tables initialize properly."""
    tab_widget = gui_window.findChild(QTabWidget)
    assert tab_widget is not None
    assert tab_widget.count() == 8

    tab_titles = [tab_widget.tabText(i) for i in range(tab_widget.count())]
    assert tab_titles == [
        "Geometry",
        "Fluid",
        "Simulation",
        "Boundary Conditions",
        "Steady State Matching",
        "Transient Matching",
        "Results",
        "Export",
    ]

    # Geometry tab defaults
    assert gui_window.diameter_input["spinbox"].value() == pytest.approx(1.2192)
    assert gui_window.roughness_input["spinbox"].value() == pytest.approx(0.045)
    assert gui_window.nodes_input["spinbox"].value() == 80
    assert gui_window.elevation_table.columnCount() == 2

    # Fluid tab defaults
    assert isinstance(gui_window.gas_composition, dict)
    assert gui_window.gas_composition["Methane"] == pytest.approx(0.963636)
    assert gui_window.pvt_plot_combo.count() == 8

    # Simulation tab defaults
    assert gui_window.mass_flow_input["spinbox"].value() == pytest.approx(160.0)
    assert gui_window.p_inlet_input["spinbox"].value() == pytest.approx(69.0)
    assert gui_window.p_outlet_input["spinbox"].value() == pytest.approx(62.0)
    assert gui_window.t_inlet_input["spinbox"].value() == pytest.approx(25.0)
    assert gui_window.t_outlet_input["spinbox"].value() == pytest.approx(15.0)
    assert gui_window.hrm_trip_pressure_input["spinbox"].value() == pytest.approx(40.0)
    assert gui_window.rtol_input.value() == pytest.approx(1e-5)
    assert gui_window.atol_input.value() == pytest.approx(1e-5)
    assert gui_window.max_step_input["spinbox"].value() == pytest.approx(120.0)

    # Boundary Conditions tab defaults
    assert gui_window.bc_mode_combo.count() == 3
    assert gui_window.inlet_table.rowCount() == 3
    assert gui_window.outlet_table.rowCount() == 2

    # Matching, Results, and Export tabs
    assert gui_window.ss_matching_table.rowCount() == 1
    assert gui_window.ss_matching_table.columnCount() == 5
    assert gui_window.tm_table.columnCount() == 7
    assert len(gui_window.plot_checkboxes) == 14
    assert len(gui_window.export_checkboxes) == 9


def test_get_config_dict_plant_to_si_unit_conversions(gui_window: PipelineSimulatorGUI):
    """
    Verify `get_config_dict()` accurately converts plant engineering units
    (`barg`, `degC`, `mm`, `hours`) into strict SI (`Pa` abs, `K`, `m`, `s`).
    """
    gui_window.load_pvt_file_direct(str(SHIPPED_PVT_NPZ))
    gui_window.load_elevation_file_direct(str(SHIPPED_ELEV_CSV))

    # Set explicit plant-unit values
    gui_window.diameter_input["spinbox"].setValue(1.2192)
    gui_window.roughness_input["spinbox"].setValue(0.0747)       # mm -> 7.47e-5 m
    gui_window.nodes_input["spinbox"].setValue(40)
    gui_window.mass_flow_input["spinbox"].setValue(145.5)        # kg/s
    gui_window.p_inlet_input["spinbox"].setValue(70.0)           # barg -> Pa abs
    gui_window.p_outlet_input["spinbox"].setValue(61.5)          # barg -> Pa abs
    gui_window.t_inlet_input["spinbox"].setValue(35.0)           # degC -> 308.15 K
    gui_window.t_outlet_input["spinbox"].setValue(18.5)          # degC -> 291.65 K
    gui_window.hrm_trip_pressure_input["spinbox"].setValue(42.0) # barg -> Pa abs

    start_dt = datetime(2026, 5, 1, 8, 0, 0)
    end_dt = start_dt + timedelta(hours=12)                      # 12 h -> 43,200 s
    gui_window.start_datetime.setDateTime(
        QDateTime.fromSecsSinceEpoch(int(start_dt.timestamp()), Qt.TimeSpec.LocalTime)
    )
    gui_window.end_datetime.setDateTime(
        QDateTime.fromSecsSinceEpoch(int(end_dt.timestamp()), Qt.TimeSpec.LocalTime)
    )

    # Test multiplier schedule mode with hour-to-second ramp transition conversion
    gui_window.bc_mode_combo.setCurrentIndex(1)  # Multiplier
    gui_window.populate_boundary_table(gui_window.inlet_table, [0.0, 4.0, 8.0], [1.0, 0.85, 1.05])
    gui_window.populate_boundary_table(gui_window.outlet_table, [0.0, 6.0], [1.0, 1.15])
    gui_window.inlet_transition_input["spinbox"].setValue(0.25)  # 0.25 h -> 900 s
    gui_window.outlet_transition_input["spinbox"].setValue(0.5)  # 0.50 h -> 1800 s

    cfg = gui_window.get_config_dict()

    assert cfg["length"] == pytest.approx(450085.0)
    assert cfg["elevation_change"] == pytest.approx(751.0 - 462.0)
    assert cfg["diameter"] == pytest.approx(1.2192)
    assert cfg["roughness"] == pytest.approx(7.47e-5)
    assert cfg["n_nodes"] == 40
    assert cfg["mass_flow"] == pytest.approx(145.5)
    assert cfg["p_inlet"] == pytest.approx((70.0 + P_ATM_BAR) * 1e5)
    assert cfg["p_outlet"] == pytest.approx((61.5 + P_ATM_BAR) * 1e5)
    assert cfg["T_inlet"] == pytest.approx(35.0 + 273.15)
    assert cfg["T_outlet"] == pytest.approx(18.5 + 273.15)
    assert cfg["hrm_trip_pressure"] == pytest.approx((42.0 + P_ATM_BAR) * 1e5)
    assert cfg["t_end"] == pytest.approx(43200.0)
    assert cfg["bc_mode"] == "multiplier"
    np.testing.assert_allclose(cfg["inlet_times_hr"], [0.0, 4.0, 8.0])
    np.testing.assert_allclose(cfg["inlet_multipliers"], [1.0, 0.85, 1.05])
    assert cfg["inlet_transition"] == pytest.approx(900.0)
    assert cfg["outlet_transition"] == pytest.approx(1800.0)


# ==============================================================================
# 2. Export / Import Configuration Roundtrip to `tmp_path / "test_cfg.json"`
# ==============================================================================


def test_export_and_import_configuration_roundtrip(
    gui_window: PipelineSimulatorGUI, tmp_path: Path
):
    """
    Export configuration to `tmp_path / "test_cfg.json"` (never touching
    `configs/simulation_config.json`), mutate GUI fields, re-import, and verify
    exact SI <-> plant unit roundtrip fidelity.
    """
    sim_cfg_before = _file_fingerprint(SIM_CONFIG_JSON)
    export_target = tmp_path / "test_cfg.json"

    gui_window.load_pvt_file_direct(str(SHIPPED_PVT_NPZ))
    gui_window.load_elevation_file_direct(str(SHIPPED_ELEV_CSV))
    # Embed inline table schedules so boundary arrays roundtrip cleanly
    gui_window.export_paths_only_cb.setChecked(False)

    gui_window.diameter_input["spinbox"].setValue(1.1500)
    gui_window.roughness_input["spinbox"].setValue(0.0625)
    gui_window.nodes_input["spinbox"].setValue(60)
    gui_window.mass_flow_input["spinbox"].setValue(132.25)
    gui_window.p_inlet_input["spinbox"].setValue(71.25)
    gui_window.p_outlet_input["spinbox"].setValue(59.75)
    gui_window.t_inlet_input["spinbox"].setValue(32.5)
    gui_window.t_outlet_input["spinbox"].setValue(19.0)
    gui_window.hrm_trip_pressure_input["spinbox"].setValue(41.5)
    gui_window.rtol_input.setValue(2e-5)
    gui_window.atol_input.setValue(3e-5)
    gui_window.max_step_input["spinbox"].setValue(90.0)

    start_dt = datetime(2026, 6, 15, 6, 0, 0)
    end_dt = start_dt + timedelta(hours=10)
    gui_window.start_datetime.setDateTime(
        QDateTime.fromSecsSinceEpoch(int(start_dt.timestamp()), Qt.TimeSpec.LocalTime)
    )
    gui_window.end_datetime.setDateTime(
        QDateTime.fromSecsSinceEpoch(int(end_dt.timestamp()), Qt.TimeSpec.LocalTime)
    )

    gui_window.bc_mode_combo.setCurrentIndex(2)  # Absolute schedule
    gui_window.populate_boundary_table(gui_window.inlet_table, [0.0, 3.0, 7.0], [130.0, 155.0, 125.0])
    gui_window.populate_boundary_table(gui_window.outlet_table, [0.0, 5.0], [130.0, 140.0])
    gui_window.inlet_transition_input["spinbox"].setValue(0.20)
    gui_window.outlet_transition_input["spinbox"].setValue(0.40)

    with (
        patch.object(
            QFileDialog,
            "getSaveFileName",
            return_value=(str(export_target), "JSON Files (*.json)"),
        ),
        patch.object(QMessageBox, "information"),
        patch.object(QMessageBox, "critical"),
    ):
        gui_window.export_configuration()

    assert export_target.exists()
    assert _file_fingerprint(SIM_CONFIG_JSON) == sim_cfg_before

    saved_json = json.loads(export_target.read_text())
    assert saved_json["roughness"] == pytest.approx(6.25e-5)
    assert saved_json["p_inlet"] == pytest.approx((71.25 + P_ATM_BAR) * 1e5)
    assert saved_json["T_inlet"] == pytest.approx(32.5 + 273.15)
    assert saved_json["hrm_trip_pressure_barg"] == pytest.approx(41.5)
    assert saved_json["bc_mode"] == "absolute"
    assert saved_json["inlet_abs_values"] == [130.0, 155.0, 125.0]

    # Scramble widgets before importing back
    gui_window.diameter_input["spinbox"].setValue(0.5)
    gui_window.roughness_input["spinbox"].setValue(0.01)
    gui_window.nodes_input["spinbox"].setValue(20)
    gui_window.p_inlet_input["spinbox"].setValue(50.0)
    gui_window.t_inlet_input["spinbox"].setValue(10.0)
    gui_window.bc_mode_combo.setCurrentIndex(0)

    with (
        patch.object(QMessageBox, "information"),
        patch.object(QMessageBox, "critical"),
    ):
        gui_window.import_configuration(str(export_target))

    assert _file_fingerprint(SIM_CONFIG_JSON) == sim_cfg_before
    assert gui_window.diameter_input["spinbox"].value() == pytest.approx(1.1500)
    assert gui_window.roughness_input["spinbox"].value() == pytest.approx(0.0625)
    assert gui_window.nodes_input["spinbox"].value() == 60
    assert gui_window.mass_flow_input["spinbox"].value() == pytest.approx(132.25)
    assert gui_window.p_inlet_input["spinbox"].value() == pytest.approx(71.25)
    assert gui_window.p_outlet_input["spinbox"].value() == pytest.approx(59.75)
    assert gui_window.t_inlet_input["spinbox"].value() == pytest.approx(32.5)
    assert gui_window.t_outlet_input["spinbox"].value() == pytest.approx(19.0)
    assert gui_window.hrm_trip_pressure_input["spinbox"].value() == pytest.approx(41.5)
    assert gui_window.bc_mode_combo.currentIndex() == 2
    assert gui_window.inlet_transition_input["spinbox"].value() == pytest.approx(0.20)
    assert gui_window.outlet_transition_input["spinbox"].value() == pytest.approx(0.40)

    inlet_hrs, inlet_vals = gui_window.read_boundary_table(gui_window.inlet_table)
    assert inlet_hrs == pytest.approx([0.0, 3.0, 7.0])
    assert inlet_vals == pytest.approx([130.0, 155.0, 125.0])


# ==============================================================================
# 3. `CompositionDialog` (`GUI/dialogs.py`) & `normalize_composition`
# ==============================================================================


def test_composition_dialog_defaults_normalization_and_validation(qapp):
    """
    Verify `CompositionDialog` default ISG gas mix (~100%), `normalize_composition`
    helper, and modal validation rules for valid, >1.0, and empty compositions.
    """
    dlg = CompositionDialog()
    try:
        assert len(dlg.components) == 21
        assert len(dlg.input_fields) == 21

        # Default ISG pipeline gas sums to 0.999695 (~100%) and shows green sum label
        default_sum = sum(sb.value() for sb in dlg.input_fields.values())
        assert default_sum == pytest.approx(0.999695, abs=1e-6)
        assert "0.99969500" in dlg.sum_label.text()
        assert "#00ff00" in dlg.sum_label.styleSheet()

        # Normalization helper scales to exact unity and strips 0-valued components
        norm_comp, raw_total = normalize_composition(dlg.get_composition())
        assert raw_total == pytest.approx(0.999695, abs=1e-6)
        assert sum(norm_comp.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(v > 0.0 for v in norm_comp.values())
        assert "Neopentane" not in norm_comp

        with pytest.raises(ValueError, match="zero total"):
            normalize_composition({"Methane": 0.0, "Nitrogen": 0.0})

        # Valid save: strips zero components and accepts dialog
        dlg.validate_and_save()
        assert dlg.result() == QDialog.DialogCode.Accepted
        saved = dlg.get_composition()
        assert all(v > 0.0 for v in saved.values())
        assert saved["Methane"] == pytest.approx(0.963636)
    finally:
        dlg.close()

    # Invalid (> 1.0) composition: rejected with warning, red sum indicator
    dlg_over = CompositionDialog(initial_composition={"Methane": 0.75, "Ethane": 0.50})
    try:
        assert "#ff0000" in dlg_over.sum_label.styleSheet()
        with patch.object(QMessageBox, "warning") as mock_warn:
            dlg_over.validate_and_save()
            mock_warn.assert_called_once()
            assert "Invalid Composition" in mock_warn.call_args[0][1]
        assert dlg_over.result() != QDialog.DialogCode.Accepted
    finally:
        dlg_over.close()

    # Empty (all 0.0) composition: rejected with warning, orange sum indicator
    dlg_empty = CompositionDialog()
    try:
        for sb in dlg_empty.input_fields.values():
            sb.setValue(0.0)
        assert "#ffaa00" in dlg_empty.sum_label.styleSheet()
        with patch.object(QMessageBox, "warning") as mock_warn:
            dlg_empty.validate_and_save()
            mock_warn.assert_called_once()
            assert "Empty Composition" in mock_warn.call_args[0][1]
        assert dlg_empty.result() != QDialog.DialogCode.Accepted
    finally:
        dlg_empty.close()


# ==============================================================================
# 4. `GUI/threads.py`: `detect_hrm_trips` & `SimulationThread` Ramp/BC Logic
# ==============================================================================


def test_detect_hrm_trips_linear_crossing_and_edge_cases(qapp):
    """Verify exact linear crossing interpolation, transposed arrays, and fallback trips."""
    thread = SimulationThread({})
    trip_pa = 4_100_000.0

    # 1. Exact linear crossing between t=100 (4.5 MPa) and t=200 (3.5 MPa) -> t = 140.0 s
    results_crossing = {
        "times": np.array([0.0, 100.0, 200.0, 300.0]),
        "pressures": np.array(
            [
                [7.0e6, 6.0e6, 5.0e6],
                [6.8e6, 5.6e6, 4.5e6],
                [6.5e6, 5.0e6, 3.5e6],
                [6.3e6, 4.8e6, 3.2e6],
            ]
        ),
        "simulation_start_datetime": datetime(2026, 4, 1, 0, 0, 0),
    }
    events = thread.detect_hrm_trips(results_crossing, trip_pa)
    assert len(events) == 1
    assert events[0]["type"] == "HRM_TRIP_START"
    assert events[0]["time"] == pytest.approx(140.0)
    assert events[0]["pressure_pa"] == pytest.approx(trip_pa)
    assert events[0]["pressure_barg"] == pytest.approx((trip_pa - 101325.0) / 1e5)

    # 2. Transposed pressure shape (n_nodes, n_times) produces identical crossing time
    results_transposed = {
        "times": results_crossing["times"],
        "pressures": results_crossing["pressures"].T,
    }
    events_T = thread.detect_hrm_trips(results_transposed, trip_pa)
    assert len(events_T) == 1
    assert events_T[0]["time"] == pytest.approx(140.0)

    # 3. Healthy trajectory strictly above trip pressure -> empty list
    results_healthy = {
        "times": np.array([0.0, 100.0, 200.0]),
        "pressures": np.full((3, 4), 6.2e6),
    }
    assert thread.detect_hrm_trips(results_healthy, trip_pa) == []

    # 4. Fallback: trajectory starts and stays below threshold without downward crossing
    results_already_below = {
        "times": np.array([0.0, 60.0, 120.0]),
        "pressures": np.array([[6.0e6, 3.9e6], [6.0e6, 3.8e6], [6.0e6, 3.7e6]]),
    }
    events_fb = thread.detect_hrm_trips(results_already_below, trip_pa)
    assert len(events_fb) == 1
    assert events_fb[0]["time"] == pytest.approx(0.0)
    assert events_fb[0]["pressure_pa"] == pytest.approx(3.9e6)


def test_simulation_thread_absolute_and_multiplier_bc_ramp_helpers(qapp):
    """
    Verify `SimulationThread.run()` constructs exact piecewise-linear `make_absolute_bc`
    splines (scalar, per-event array, and overlapping-ramp cases) as well as multiplier
    schedule dictionaries, and wires trip detection into emitted `results`.
    """
    captured = {}

    def fake_run_pipeline_simulation(
        pipeline,
        fluid,
        operating,
        sim_cfg,
        data_files_config=None,
        boundary_conditions_override=None,
        inlet_schedule_override=None,
        outlet_schedule_override=None,
        inlet_temp_schedule_override=None,
        outlet_temp_schedule_override=None,
        kc_multiplier=1.0,
        kc_model=None,
        drift_info=None,
        verbose=True,
    ):
        captured["bc_override"] = boundary_conditions_override
        captured["inlet_sched"] = inlet_schedule_override
        captured["outlet_sched"] = outlet_schedule_override
        captured["kc_multiplier"] = kc_multiplier
        return {
            "times": np.array([0.0, 1800.0, 3600.0]),
            "pressures": np.array([[7.0e6, 6.2e6], [6.8e6, 4.5e6], [6.5e6, 3.5e6]]),
        }

    base_cfg = {
        "length": 450085.0,
        "diameter": 1.2192,
        "roughness": 4.5e-5,
        "elevation_change": 289.0,
        "n_nodes": 20,
        "fluid_name": "Multi-Component Mixture",
        "mass_flow": 140.0,
        "p_inlet": 7.0e6,
        "p_outlet": 6.2e6,
        "T_inlet": 300.0,
        "T_outlet": 290.0,
        "hrm_trip_pressure": 4.0e6,
        "t_end": 18000.0,
        "rtol": 1e-5,
        "atol": 1e-5,
        "max_step": 120.0,
        "use_lru_cache": True,
        "pvt_file": str(SHIPPED_PVT_NPZ),
        "elevation_file": str(SHIPPED_ELEV_CSV),
        "kc_multiplier": 0.99,
    }

    # Case A: Absolute BC mode with scalar transition on inlet and overlapping array transitions on outlet
    abs_cfg = {
        **base_cfg,
        "bc_mode": "absolute",
        # Inlet: flat 100 at t=0, ramps 100->140 over [3600, 5400], ramps 140->80 over [10800, 12600]
        "inlet_times_hr": np.array([0.0, 1.0, 3.0]),
        "inlet_abs_values": np.array([100.0, 140.0, 80.0]),
        "inlet_transition": 1800.0,
        # Outlet: event at 1.0 h with 7200 s (2 h) ramp overlaps next event at 2.0 h!
        "outlet_times_hr": np.array([0.0, 1.0, 2.0]),
        "outlet_abs_values": np.array([110.0, 150.0, 90.0]),
        "outlet_transition": np.array([600.0, 7200.0, 1800.0]),
    }

    emitted_results = []
    emitted_errors = []
    thread_abs = SimulationThread(abs_cfg)
    thread_abs.finished.connect(emitted_results.append)
    thread_abs.error.connect(emitted_errors.append)

    with patch("GUI.threads.ISG.run_pipeline_simulation", side_effect=fake_run_pipeline_simulation):
        thread_abs.run()

    assert emitted_errors == []
    assert len(emitted_results) == 1

    bc = captured["bc_override"]
    assert bc is not None
    # Verify piecewise-linear inlet ramp & boundary clamping
    assert bc.inlet_flow_func(-100.0) == pytest.approx(100.0)
    assert bc.inlet_flow_func(0.0) == pytest.approx(100.0)
    assert bc.inlet_flow_func(3600.0) == pytest.approx(100.0)
    assert bc.inlet_flow_func(4500.0) == pytest.approx(120.0)   # midpoint of [3600, 5400]
    assert bc.inlet_flow_func(5400.0) == pytest.approx(140.0)
    assert bc.inlet_flow_func(10800.0) == pytest.approx(140.0)
    assert bc.inlet_flow_func(11700.0) == pytest.approx(110.0)  # midpoint of [10800, 12600]
    assert bc.inlet_flow_func(12600.0) == pytest.approx(80.0)
    assert bc.inlet_flow_func(50000.0) == pytest.approx(80.0)

    # Verify overlapping outlet ramp: (3600, 110) -> (7200, 90) directly without time-reversal
    assert bc.outlet_flow_func(3600.0) == pytest.approx(110.0)
    assert bc.outlet_flow_func(5400.0) == pytest.approx(100.0)
    assert bc.outlet_flow_func(7200.0) == pytest.approx(90.0)
    assert bc.Tinlet_func(1234.0) == pytest.approx(300.0)
    assert bc.Toutlet_func(1234.0) == pytest.approx(290.0)

    # Trip between 1800 s (4.5 MPa) and 3600 s (3.5 MPa) at 4.0 MPa -> 2700.0 s
    assert len(emitted_results[0]["trip_events"]) == 1
    assert emitted_results[0]["trip_events"][0]["time"] == pytest.approx(2700.0)

    # Case B: Multiplier BC mode passes schedule dicts cleanly
    mult_cfg = {
        **base_cfg,
        "bc_mode": "multiplier",
        "inlet_times_hr": np.array([0.0, 2.0]),
        "inlet_multipliers": np.array([1.0, 0.8]),
        "inlet_transition": 600.0,
        "outlet_times_hr": np.array([0.0, 4.0]),
        "outlet_multipliers": np.array([1.0, 1.1]),
        "outlet_transition": 1200.0,
    }
    thread_mult = SimulationThread(mult_cfg)
    with patch("GUI.threads.ISG.run_pipeline_simulation", side_effect=fake_run_pipeline_simulation):
        thread_mult.run()

    assert captured["bc_override"] is None
    assert captured["inlet_sched"]["transition_time"] == pytest.approx(600.0)
    np.testing.assert_allclose(captured["inlet_sched"]["multipliers"], [1.0, 0.8])
    assert captured["outlet_sched"]["transition_time"] == pytest.approx(1200.0)
    assert captured["kc_multiplier"] == pytest.approx(0.99)

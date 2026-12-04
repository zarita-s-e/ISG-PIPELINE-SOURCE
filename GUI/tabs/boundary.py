# ==============================================================================
# BOUNDARY CONDITIONS TAB MIXIN
# ------------------------------------------------------------------------------
# Injects the complex UI components required for defining transient boundary 
# conditions. This includes dynamic QTableWidgets for scheduling time-dependent 
# mass flow multipliers or absolute setpoints at the KBA and HRM nodes.
# ==============================================================================

import sys
import numpy as np
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import os
import io
import contextlib
import pandas as pd
from pathlib import Path
import json
import webbrowser
import glob
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.optimize import minimize_scalar
import engine as ISG
from engine.utils import normalize_composition, NumpyEncoder

class BoundaryTabMixin:
    """
    A GUI mixin class providing layout and event logic for the boundary conditions tab.
    Allows the user to orchestrate time-dependent mass-flow disturbances and
    cyclic / look-ahead thermal boundary profiles at KBA (inlet) and HRM (outlet).
    """
    
    def create_boundary_tab(self):
        """Create boundary conditions tab with flow schedules and thermal boundary modes."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        
        # 1. Flow Boundary Condition Mode
        mode_group = QGroupBox("Mass Flow Boundary Condition Mode")
        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(12)
        mode_label = QLabel("Flow Schedule Mode:")
        mode_label.setMinimumWidth(140)
        self.bc_mode_combo = QComboBox()
        self.bc_mode_combo.addItems(["Auto (Default)", "Multiplier Schedule", "Absolute Schedule"])
        self.bc_mode_combo.currentIndexChanged.connect(self.on_bc_mode_changed)
        self.bc_mode_combo.setMinimumWidth(220)
        mode_layout.addWidget(mode_label)
        mode_layout.addWidget(self.bc_mode_combo)
        mode_layout.addStretch()
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        # Helper for compact transition row inside side-by-side flow boxes
        def _create_compact_trans_row(default_val, tooltip):
            row_layout = QHBoxLayout()
            row_layout.setSpacing(6)
            lbl = QLabel("Transition (h):")
            lbl.setToolTip(tooltip)
            sb = QDoubleSpinBox()
            sb.setRange(0.001, 24.0)
            sb.setDecimals(3)
            sb.setValue(default_val)
            sb.setSingleStep(0.01)
            sb.setFixedWidth(82)
            sb.setAlignment(Qt.AlignmentFlag.AlignRight)
            sb.setToolTip(tooltip)
            row_layout.addWidget(lbl)
            row_layout.addWidget(sb)
            return {'layout': row_layout, 'spinbox': sb, 'label': lbl}
        
        # 2. Side-by-side Inlet & Outlet Flow Boundary Groups
        flow_split_layout = QHBoxLayout()
        flow_split_layout.setSpacing(8)
        compact_btn_style = "QPushButton { padding: 2px 4px; min-height: 20px; min-width: 48px; font-size: 8.5pt; }"

        # Inlet boundary group
        self.inlet_group = QGroupBox("Inlet Flow Boundary (KBA)")
        inlet_layout = QVBoxLayout()
        inlet_layout.setContentsMargins(6, 8, 6, 6)
        inlet_layout.setSpacing(5)
        
        self.inlet_table = QTableWidget(3, 2)
        self.inlet_table.setHorizontalHeaderLabels(["Date/Time", "Value"])
        self.inlet_table.verticalHeader().setVisible(False)
        self.inlet_table.setMinimumWidth(0)
        self.inlet_table.setMinimumHeight(88)
        self.inlet_table.setMaximumHeight(108)
        self.inlet_table.setColumnWidth(0, 155)
        self.inlet_table.setColumnWidth(1, 70)
        self.inlet_table.horizontalHeader().setStretchLastSection(True)
        
        self.inlet_default_hours = [0.0, 4.0, 8.0]
        self.inlet_default_values = [1.0, 0.7, 1.0]
        inlet_layout.addWidget(self.inlet_table)
        
        inlet_btn_layout = QHBoxLayout()
        inlet_btn_layout.setSpacing(4)
        self.inlet_add_btn = QPushButton("➕ Add")
        self.inlet_add_btn.clicked.connect(lambda: self.add_table_row(self.inlet_table))
        self.inlet_add_btn.setToolTip("Add a new inlet time point")
        self.inlet_import_btn = QPushButton("📥 CSV")
        self.inlet_import_btn.clicked.connect(lambda: self.import_boundary_csv(self.inlet_table))
        self.inlet_import_btn.setToolTip("Import inlet boundary conditions from CSV file")
        self.inlet_remove_btn = QPushButton("➖ Del")
        self.inlet_remove_btn.clicked.connect(lambda: self.remove_table_row(self.inlet_table))
        self.inlet_remove_btn.setToolTip("Remove selected inlet row")
        self.inlet_clear_btn = QPushButton("🗑️ Clear")
        self.inlet_clear_btn.clicked.connect(lambda: self.clear_table(self.inlet_table))
        self.inlet_clear_btn.setToolTip("Clear all inlet rows")
        for btn in (self.inlet_add_btn, self.inlet_import_btn, self.inlet_remove_btn, self.inlet_clear_btn):
            btn.setStyleSheet(compact_btn_style)
            btn.setMinimumWidth(0)
            btn.setMaximumWidth(86)
            inlet_btn_layout.addWidget(btn)
        inlet_layout.addLayout(inlet_btn_layout)
        
        trans_layout = QHBoxLayout()
        trans_layout.setSpacing(6)
        self.inlet_transition_input = _create_compact_trans_row(
            0.167, "Duration of transition between inlet flow levels in hours"
        )
        trans_layout.addLayout(self.inlet_transition_input['layout'])
        self.inlet_individual_check = QCheckBox("Per-row")
        self.inlet_individual_check.setToolTip("Define individual transitions in table")
        self.inlet_individual_check.toggled.connect(
            lambda checked: self.on_individual_transition_changed(checked, self.inlet_table, self.inlet_transition_input)
        )
        trans_layout.addWidget(self.inlet_individual_check)
        trans_layout.addStretch()
        inlet_layout.addLayout(trans_layout)
        
        self.inlet_group.setLayout(inlet_layout)
        flow_split_layout.addWidget(self.inlet_group, 1)
        
        # Outlet boundary group
        self.outlet_group = QGroupBox("Outlet Flow Boundary (HRM)")
        outlet_layout = QVBoxLayout()
        outlet_layout.setContentsMargins(6, 8, 6, 6)
        outlet_layout.setSpacing(5)
        
        self.outlet_table = QTableWidget(2, 2)
        self.outlet_table.setHorizontalHeaderLabels(["Date/Time", "Value"])
        self.outlet_table.verticalHeader().setVisible(False)
        self.outlet_table.setMinimumWidth(0)
        self.outlet_table.setMinimumHeight(88)
        self.outlet_table.setMaximumHeight(108)
        self.outlet_table.setColumnWidth(0, 155)
        self.outlet_table.setColumnWidth(1, 70)
        self.outlet_table.horizontalHeader().setStretchLastSection(True)
        
        self.outlet_default_hours = [0.0, 6.0]
        self.outlet_default_values = [1.0, 1.2]
        outlet_layout.addWidget(self.outlet_table)
        
        outlet_btn_layout = QHBoxLayout()
        outlet_btn_layout.setSpacing(4)
        self.outlet_add_btn = QPushButton("➕ Add")
        self.outlet_add_btn.clicked.connect(lambda: self.add_table_row(self.outlet_table))
        self.outlet_add_btn.setToolTip("Add a new outlet time point")
        self.outlet_import_btn = QPushButton("📥 CSV")
        self.outlet_import_btn.clicked.connect(lambda: self.import_boundary_csv(self.outlet_table))
        self.outlet_import_btn.setToolTip("Import outlet boundary conditions from CSV file")
        self.outlet_remove_btn = QPushButton("➖ Del")
        self.outlet_remove_btn.clicked.connect(lambda: self.remove_table_row(self.outlet_table))
        self.outlet_remove_btn.setToolTip("Remove selected outlet row")
        self.outlet_clear_btn = QPushButton("🗑️ Clear")
        self.outlet_clear_btn.clicked.connect(lambda: self.clear_table(self.outlet_table))
        self.outlet_clear_btn.setToolTip("Clear all outlet rows")
        for btn in (self.outlet_add_btn, self.outlet_import_btn, self.outlet_remove_btn, self.outlet_clear_btn):
            btn.setStyleSheet(compact_btn_style)
            btn.setMinimumWidth(0)
            btn.setMaximumWidth(86)
            outlet_btn_layout.addWidget(btn)
        outlet_layout.addLayout(outlet_btn_layout)
        
        out_trans_layout = QHBoxLayout()
        out_trans_layout.setSpacing(6)
        self.outlet_transition_input = _create_compact_trans_row(
            0.5, "Duration of transition between outlet flow levels in hours"
        )
        out_trans_layout.addLayout(self.outlet_transition_input['layout'])
        self.outlet_individual_check = QCheckBox("Per-row")
        self.outlet_individual_check.setToolTip("Define individual transitions in table")
        self.outlet_individual_check.toggled.connect(
            lambda checked: self.on_individual_transition_changed(checked, self.outlet_table, self.outlet_transition_input)
        )
        out_trans_layout.addWidget(self.outlet_individual_check)
        out_trans_layout.addStretch()
        outlet_layout.addLayout(out_trans_layout)
        
        self.outlet_group.setLayout(outlet_layout)
        flow_split_layout.addWidget(self.outlet_group, 1)
        layout.addLayout(flow_split_layout)
        
        # Initially disable boundary flow tables (auto mode)
        self.inlet_group.setEnabled(False)
        self.outlet_group.setEnabled(False)

        # 3. Temperature Boundary Conditions (Constant | Diurnal Two-Scale | CSV Look-Ahead Split)
        self.temp_bc_group = QGroupBox("Temperature Boundary Conditions (KBA / HRM Thermal Model)")
        temp_outer_layout = QVBoxLayout()
        temp_outer_layout.setSpacing(8)

        # Mode selector row
        temp_mode_row = QHBoxLayout()
        temp_mode_row.setSpacing(10)
        temp_mode_lbl = QLabel("Temperature Boundary Mode:")
        temp_mode_lbl.setStyleSheet("font-weight: bold; color: #88ccff;")
        self.temp_bc_mode_combo = QComboBox()
        self.temp_bc_mode_combo.addItem("Constant (Initial T_in / T_out)", "constant")
        self.temp_bc_mode_combo.addItem("Diurnal / Two-Scale Corridor", "diurnal")
        self.temp_bc_mode_combo.addItem("CSV Look-Ahead Split (SCADA vs Kalman)", "csv_lookahead")
        self.temp_bc_mode_combo.setMinimumWidth(290)
        self.temp_bc_mode_combo.currentIndexChanged.connect(self.on_temp_bc_mode_changed)
        temp_mode_row.addWidget(temp_mode_lbl)
        temp_mode_row.addWidget(self.temp_bc_mode_combo)
        temp_mode_row.addStretch()
        temp_outer_layout.addLayout(temp_mode_row)

        # Content row: Controls stack on left + Live Preview Canvas on right
        temp_body_layout = QHBoxLayout()
        temp_body_layout.setSpacing(8)

        self.temp_bc_stack = QStackedWidget()
        self.temp_bc_stack.setFixedWidth(285)

        # --- Page 0: Constant Initial Temperatures ---
        page_const = QWidget()
        const_layout = QVBoxLayout(page_const)
        const_layout.setContentsMargins(4, 4, 4, 4)
        const_info = QLabel(
            "Static boundary mode: holds initial KBA inlet and HRM outlet temperatures "
            "from the Simulation tab constant across the entire horizon.\n\n"
            "Switch to 'Diurnal / Two-Scale Corridor' for synthetic solar + Saharan synoptic "
            "cycles, or 'CSV Look-Ahead Split' for SCADA vs. Causal Kalman forecasting."
        )
        const_info.setWordWrap(True)
        const_info.setStyleSheet("color: #cccccc; font-size: 9pt;")
        const_layout.addWidget(const_info)
        self.preview_const_btn = QPushButton("📈 Preview Constant Profile")
        self.preview_const_btn.clicked.connect(self.preview_thermal_profile)
        const_layout.addWidget(self.preview_const_btn)
        const_layout.addStretch()
        self.temp_bc_stack.addWidget(page_const)

        # --- Page 1: Diurnal / Two-Scale Corridor Mode ---
        page_diurnal = QWidget()
        diurnal_grid = QGridLayout(page_diurnal)
        diurnal_grid.setContentsMargins(2, 2, 2, 2)
        diurnal_grid.setSpacing(5)

        def _make_dspin(val, lo, hi, dec=2, step=0.5, tip=""):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setValue(val)
            sb.setSingleStep(step)
            sb.setAlignment(Qt.AlignmentFlag.AlignRight)
            sb.setToolTip(tip)
            return sb

        # KBA [T_in_min, T_in_max] (°C)
        diurnal_grid.addWidget(QLabel("KBA T_in (°C):"), 0, 0)
        self.diurnal_t_in_min = _make_dspin(38.0, -50.0, 200.0, 2, 0.5, "Lower corridor bound for KBA inlet temp (°C)")
        self.diurnal_t_in_max = _make_dspin(54.0, -50.0, 200.0, 2, 0.5, "Upper corridor bound for KBA inlet temp (°C)")
        self.diurnal_t_in_min.setFixedWidth(78)
        self.diurnal_t_in_max.setFixedWidth(78)
        diurnal_grid.addWidget(self.diurnal_t_in_min, 0, 1)
        diurnal_grid.addWidget(self.diurnal_t_in_max, 0, 2)

        # HRM [T_out_min, T_out_max] (°C)
        diurnal_grid.addWidget(QLabel("HRM T_out (°C):"), 1, 0)
        self.diurnal_t_out_min = _make_dspin(14.0, -50.0, 200.0, 2, 0.5, "Lower corridor bound for HRM outlet temp (°C)")
        self.diurnal_t_out_max = _make_dspin(22.5, -50.0, 200.0, 2, 0.5, "Upper corridor bound for HRM outlet temp (°C)")
        self.diurnal_t_out_min.setFixedWidth(78)
        self.diurnal_t_out_max.setFixedWidth(78)
        diurnal_grid.addWidget(self.diurnal_t_out_min, 1, 1)
        diurnal_grid.addWidget(self.diurnal_t_out_max, 1, 2)

        # Start Clock Hour (0-23 h)
        diurnal_grid.addWidget(QLabel("Start Hour (0–23 h):"), 2, 0)
        self.diurnal_start_hour = QSpinBox()
        self.diurnal_start_hour.setRange(0, 23)
        self.diurnal_start_hour.setValue(0)
        self.diurnal_start_hour.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.diurnal_start_hour.setToolTip("Local clock hour at simulation t = 0 (0 to 23)")
        diurnal_grid.addWidget(self.diurnal_start_hour, 2, 1, 1, 2)

        # Steady Prefix (h)
        diurnal_grid.addWidget(QLabel("Steady Prefix (h):"), 3, 0)
        self.diurnal_steady_prefix = _make_dspin(0.5, 0.0, 72.0, 2, 0.25, "Initial hold duration with dT/dt = 0 (hours)")
        diurnal_grid.addWidget(self.diurnal_steady_prefix, 3, 1, 1, 2)

        # Stochastic Weather Scale (0.0-1.5)
        diurnal_grid.addWidget(QLabel("Weather Scale:"), 4, 0)
        self.diurnal_stochastic_scale = _make_dspin(
            1.0, 0.0, 1.5, 2, 0.05,
            "0.0 = pure deterministic 2-harmonic cycle; 1.0 = full coupled synoptic + local OU weather"
        )
        diurnal_grid.addWidget(self.diurnal_stochastic_scale, 4, 1, 1, 2)

        # Random Seed
        diurnal_grid.addWidget(QLabel("Random Seed:"), 5, 0)
        self.diurnal_seed = QSpinBox()
        self.diurnal_seed.setRange(0, 999999)
        self.diurnal_seed.setValue(42)
        self.diurnal_seed.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.diurnal_seed.setToolTip("Reproducible PRNG seed for synoptic & local OU weather draws")
        diurnal_grid.addWidget(self.diurnal_seed, 5, 1, 1, 2)

        # Preview Thermal Profile button
        self.preview_thermal_btn = QPushButton("📈 Preview Thermal Profile")
        self.preview_thermal_btn.setStyleSheet("""
            QPushButton { background-color: #1f5c8a; font-weight: bold; }
            QPushButton:hover { background-color: #2977b3; }
        """)
        self.preview_thermal_btn.clicked.connect(self.preview_thermal_profile)
        diurnal_grid.addWidget(self.preview_thermal_btn, 6, 0, 1, 3)

        diurnal_grid.setRowStretch(7, 1)
        self.temp_bc_stack.addWidget(page_diurnal)

        # --- Page 2: CSV Look-Ahead Split Mode ---
        page_lookahead = QWidget()
        la_layout = QVBoxLayout(page_lookahead)
        la_layout.setContentsMargins(2, 2, 2, 2)
        la_layout.setSpacing(6)

        la_file_row = QHBoxLayout()
        la_file_row.setSpacing(5)
        self.temp_csv_load_btn = QPushButton("📂 Load CSV")
        self.temp_csv_load_btn.clicked.connect(self.load_thermal_scada_csv)
        self.temp_csv_load_btn.setToolTip("Load historical SCADA archive (e.g., TRANSIENT.csv) with DATE, INLET T, OUTLET T")
        self.temp_csv_use_tm_btn = QPushButton("↩ Use DCS Tab")
        self.temp_csv_use_tm_btn.clicked.connect(self.use_transient_df_for_lookahead)
        self.temp_csv_use_tm_btn.setToolTip("Reuse dataset already loaded in the Transient Matching tab")
        la_file_row.addWidget(self.temp_csv_load_btn)
        la_file_row.addWidget(self.temp_csv_use_tm_btn)
        la_layout.addLayout(la_file_row)

        self.temp_csv_label = QLabel("No SCADA CSV loaded")
        self.temp_csv_label.setStyleSheet("color: #aaa; font-style: italic; font-size: 9pt;")
        self.temp_csv_label.setWordWrap(True)
        la_layout.addWidget(self.temp_csv_label)

        la_grid = QGridLayout()
        la_grid.setSpacing(5)
        la_grid.addWidget(QLabel("Origin t₀ (h):"), 0, 0)
        self.lookahead_t0_spin = _make_dspin(
            120.0, 1.0, 1000.0, 1, 6.0,
            "Split origin t₀ (hours): t <= t₀ uses realized telemetry; t > t₀ compares Oracle vs Causal Kalman"
        )
        la_grid.addWidget(self.lookahead_t0_spin, 0, 1)

        la_grid.addWidget(QLabel("Driver (t > t₀):"), 1, 0)
        self.lookahead_source_combo = QComboBox()
        self.lookahead_source_combo.addItem("Causal Kalman Forecast", "kalman")
        self.lookahead_source_combo.addItem("Oracle SCADA Telemetry", "oracle")
        self.lookahead_source_combo.setToolTip(
            "Select whether t > t₀ in simulation uses Causal Kalman forecast (deployable look-ahead) "
            "or Oracle realized SCADA temperature (benchmark upper bound)."
        )
        la_grid.addWidget(self.lookahead_source_combo, 1, 1)
        la_layout.addLayout(la_grid)

        self.preview_lookahead_btn = QPushButton("📈 Preview Look-Ahead Split")
        self.preview_lookahead_btn.setStyleSheet("""
            QPushButton { background-color: #1f5c8a; font-weight: bold; }
            QPushButton:hover { background-color: #2977b3; }
        """)
        self.preview_lookahead_btn.clicked.connect(self.preview_lookahead_thermal_profile)
        la_layout.addWidget(self.preview_lookahead_btn)

        self.lookahead_metrics_label = QLabel("")
        self.lookahead_metrics_label.setStyleSheet("color: #69f0ae; font-size: 8.5pt;")
        self.lookahead_metrics_label.setWordWrap(True)
        la_layout.addWidget(self.lookahead_metrics_label)
        la_layout.addStretch()
        self.temp_bc_stack.addWidget(page_lookahead)

        temp_body_layout.addWidget(self.temp_bc_stack)

        # Embedded dark-themed Matplotlib preview canvas (fits cleanly inside 1400x900)
        self.thermal_preview_figure = Figure(figsize=(4.0, 2.5), dpi=96, facecolor="#1e1e1e")
        self.thermal_preview_canvas = FigureCanvas(self.thermal_preview_figure)
        self.thermal_preview_canvas.setMinimumSize(260, 230)
        self.thermal_preview_canvas.setMaximumWidth(560)
        self.thermal_preview_canvas.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        temp_body_layout.addWidget(self.thermal_preview_canvas, 1)

        temp_outer_layout.addLayout(temp_body_layout)
        self.temp_bc_group.setLayout(temp_outer_layout)
        layout.addWidget(self.temp_bc_group, 1)

        # Internal thermal state
        self.thermal_scada_df = None
        self.thermal_scada_file_path = None
        self.last_thermal_preview = None

        self._render_empty_thermal_preview()
        return widget

    def _render_empty_thermal_preview(self):
        """Render clean placeholder axes inside the embedded thermal preview canvas."""
        self.thermal_preview_figure.clear()
        ax = self.thermal_preview_figure.add_subplot(111)
        ax.set_facecolor("#252526")
        ax.text(
            0.5, 0.5,
            "Select a temperature mode and click\n'Preview Thermal Profile' to inspect KBA / HRM profiles",
            color="#aaaaaa", ha="center", va="center", fontsize=9, transform=ax.transAxes
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#444444")
        self.thermal_preview_figure.tight_layout(pad=0.8)
        self.thermal_preview_canvas.draw_idle()

    def get_temp_bc_mode(self) -> str:
        """Return canonical temperature boundary mode ('constant', 'diurnal', or 'csv_lookahead')."""
        if hasattr(self, 'temp_bc_mode_combo') and self.temp_bc_mode_combo is not None:
            data = self.temp_bc_mode_combo.currentData()
            if data:
                return str(data)
        return "constant"

    def set_temp_bc_mode(self, mode: str) -> None:
        """Select temperature boundary mode by key ('constant', 'diurnal', 'csv_lookahead')."""
        if not hasattr(self, 'temp_bc_mode_combo') or self.temp_bc_mode_combo is None:
            return
        target = str(mode or "constant").strip().lower()
        for idx in range(self.temp_bc_mode_combo.count()):
            if str(self.temp_bc_mode_combo.itemData(idx)).lower() == target:
                self.temp_bc_mode_combo.setCurrentIndex(idx)
                return
        self.temp_bc_mode_combo.setCurrentIndex(0)

    def on_temp_bc_mode_changed(self, index: int) -> None:
        """Switch stacked thermal control page when Temperature Mode changes."""
        if hasattr(self, 'temp_bc_stack'):
            self.temp_bc_stack.setCurrentIndex(max(0, min(index, self.temp_bc_stack.count() - 1)))

    def get_lookahead_source(self) -> str:
        """Return selected post-t0 look-ahead driver ('kalman' or 'oracle')."""
        if hasattr(self, 'lookahead_source_combo') and self.lookahead_source_combo is not None:
            data = self.lookahead_source_combo.currentData()
            if data:
                return str(data)
        return "kalman"

    def set_lookahead_source(self, source: str) -> None:
        """Select look-ahead driver ('kalman' or 'oracle')."""
        if not hasattr(self, 'lookahead_source_combo') or self.lookahead_source_combo is None:
            return
        target = str(source or "kalman").strip().lower()
        for idx in range(self.lookahead_source_combo.count()):
            if str(self.lookahead_source_combo.itemData(idx)).lower() == target:
                self.lookahead_source_combo.setCurrentIndex(idx)
                return
        self.lookahead_source_combo.setCurrentIndex(0)

    def get_thermal_bc_settings(self, relative_paths: bool = False) -> dict:
        """Collect all temperature boundary mode settings as a JSON-safe dictionary."""
        scada_path = getattr(self, 'thermal_scada_file_path', None)
        if relative_paths and scada_path and hasattr(self, 'get_relative_path'):
            scada_path = self.get_relative_path(scada_path)
        return {
            'mode': self.get_temp_bc_mode(),
            'diurnal': {
                'T_in_min_C': float(self.diurnal_t_in_min.value()),
                'T_in_max_C': float(self.diurnal_t_in_max.value()),
                'T_out_min_C': float(self.diurnal_t_out_min.value()),
                'T_out_max_C': float(self.diurnal_t_out_max.value()),
                'start_hour': int(self.diurnal_start_hour.value()),
                'steady_prefix_hr': float(self.diurnal_steady_prefix.value()),
                'stochastic_scale': float(self.diurnal_stochastic_scale.value()),
                'seed': int(self.diurnal_seed.value()),
            },
            'csv_lookahead': {
                'scada_csv_file': scada_path,
                't0_hr': float(self.lookahead_t0_spin.value()),
                'source': self.get_lookahead_source(),
            },
        }

    def apply_thermal_bc_settings(self, settings: dict) -> None:
        """Restore temperature boundary controls from a saved JSON dictionary."""
        if not isinstance(settings, dict):
            return
        mode = settings.get('mode', 'constant')
        self.set_temp_bc_mode(mode)

        diurnal = settings.get('diurnal') or {}
        if 'T_in_min_C' in diurnal:
            self.diurnal_t_in_min.setValue(float(diurnal['T_in_min_C']))
        if 'T_in_max_C' in diurnal:
            self.diurnal_t_in_max.setValue(float(diurnal['T_in_max_C']))
        if 'T_out_min_C' in diurnal:
            self.diurnal_t_out_min.setValue(float(diurnal['T_out_min_C']))
        if 'T_out_max_C' in diurnal:
            self.diurnal_t_out_max.setValue(float(diurnal['T_out_max_C']))
        if 'start_hour' in diurnal:
            self.diurnal_start_hour.setValue(int(diurnal['start_hour']))
        if 'steady_prefix_hr' in diurnal:
            self.diurnal_steady_prefix.setValue(float(diurnal['steady_prefix_hr']))
        if 'stochastic_scale' in diurnal:
            self.diurnal_stochastic_scale.setValue(float(diurnal['stochastic_scale']))
        if 'seed' in diurnal:
            self.diurnal_seed.setValue(int(diurnal['seed']))

        la = settings.get('csv_lookahead') or {}
        if 't0_hr' in la:
            self.lookahead_t0_spin.setValue(float(la['t0_hr']))
        if 'source' in la:
            self.set_lookahead_source(str(la['source']))
        csv_path = la.get('scada_csv_file')
        if csv_path:
            resolved = csv_path
            if not os.path.exists(resolved) and hasattr(self, 'get_repo_path'):
                if not os.path.isabs(resolved):
                    resolved = self.get_repo_path(resolved)
                if not os.path.exists(resolved):
                    basename = os.path.basename(resolved)
                    for cand_dir in ('data', 'configs', ''):
                        cand = self.get_repo_path(os.path.join(cand_dir, basename))
                        if os.path.exists(cand):
                            resolved = cand
                            break
            if os.path.exists(resolved):
                self.load_thermal_scada_csv_direct(resolved)

    def _get_preview_horizon_hours(self) -> float:
        """Compute preview horizon from Simulation start/end datetimes (fallback 72 h)."""
        try:
            start_dt = self.start_datetime.dateTime().toPyDateTime()
            end_dt = self.end_datetime.dateTime().toPyDateTime()
            dur_hr = (end_dt - start_dt).total_seconds() / 3600.0
            if np.isfinite(dur_hr) and dur_hr > 0.5:
                return float(dur_hr)
        except Exception:
            pass
        return 72.0

    def load_thermal_scada_csv(self):
        """Prompt user to load a historical SCADA CSV (e.g., TRANSIENT.csv) for look-ahead split."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load SCADA Temperature CSV", self.get_repo_path("data"), "CSV Files (*.csv);;All Files (*)"
        )
        if not file_path:
            return
        self.load_thermal_scada_csv_direct(file_path)

    def use_transient_df_for_lookahead(self):
        """Copy already-loaded Transient Matching DataFrame into Look-Ahead Split mode."""
        if getattr(self, 'transient_df', None) is None:
            if hasattr(self, 'output_text'):
                self.output_text.append("⚠️ No DCS CSV loaded in Transient Matching tab yet.")
            return
        src_path = getattr(self, 'tm_file_path', None) or "Transient_Matching_DCS.csv"
        self.load_thermal_scada_csv_direct(src_path, df=self.transient_df)

    def load_thermal_scada_csv_direct(self, file_path, df=None):
        """Load and validate SCADA CSV for look-ahead temperature splitting (non-blocking)."""
        try:
            if df is None:
                df = pd.read_csv(file_path, parse_dates=['DATE'])
                df.columns = df.columns.str.strip()
            else:
                df = df.copy()
                df.columns = df.columns.str.strip()

            for col in ("DATE", "INLET T", "OUTLET T"):
                if col not in df.columns:
                    raise ValueError(f"SCADA CSV missing required column '{col}'")

            df['DATE'] = pd.to_datetime(df['DATE'])
            self.thermal_scada_df = df
            self.thermal_scada_file_path = file_path

            span_hr = float((df['DATE'].iloc[-1] - df['DATE'].iloc[0]).total_seconds() / 3600.0)
            if span_hr <= 0:
                span_hr = float(max(len(df) - 1, 1))

            # Clamp t0 spinbox cleanly inside archive span
            max_t0 = max(2.0, span_hr - 1.0)
            self.lookahead_t0_spin.setRange(1.0, max_t0)
            if self.lookahead_t0_spin.value() > max_t0:
                self.lookahead_t0_spin.setValue(min(120.0, max(1.0, 0.5 * span_hr)))

            self.temp_csv_label.setText(
                f"✔ {os.path.basename(str(file_path))} ({len(df)} rows, {span_hr:.0f} h)"
            )
            self.temp_csv_label.setStyleSheet("color: #00ff00; font-style: normal; font-size: 9pt;")
            if hasattr(self, 'output_text'):
                self.output_text.append(
                    f"✅ Loaded SCADA thermal archive: {os.path.basename(str(file_path))} ({len(df)} rows, {span_hr:.1f} h)"
                )
        except Exception as e:
            self.temp_csv_label.setText(f"❌ Load error: {e}")
            self.temp_csv_label.setStyleSheet("color: #ff6666; font-size: 9pt;")
            if hasattr(self, 'output_text'):
                self.output_text.append(f"❌ Failed to load SCADA thermal CSV: {e}")

    def _compute_diurnal_preview(self):
        """Generate diurnal two-scale preview arrays using engine.thermal_model."""
        duration_hr = self._get_preview_horizon_hours()
        t_in_min_c = float(self.diurnal_t_in_min.value())
        t_in_max_c = float(self.diurnal_t_in_max.value())
        t_out_min_c = float(self.diurnal_t_out_min.value())
        t_out_max_c = float(self.diurnal_t_out_max.value())
        if t_in_min_c >= t_in_max_c:
            raise ValueError("KBA T_in min must be strictly less than KBA T_in max.")
        if t_out_min_c >= t_out_max_c:
            raise ValueError("HRM T_out min must be strictly less than HRM T_out max.")

        start_hour = int(self.diurnal_start_hour.value())
        steady_prefix_hr = float(self.diurnal_steady_prefix.value())
        stochastic_scale = float(self.diurnal_stochastic_scale.value())
        seed = int(self.diurnal_seed.value())

        import engine.thermal_model as thermal_model
        return thermal_model, {
            'duration_hr': duration_hr,
            'T_in_bounds_K': (t_in_min_c + 273.15, t_in_max_c + 273.15),
            'T_out_bounds_K': (t_out_min_c + 273.15, t_out_max_c + 273.15),
            'start_hour': start_hour,
            'steady_prefix_hr': steady_prefix_hr,
            'stochastic_scale': stochastic_scale,
            'seed': seed,
        }

    def preview_thermal_profile(self):
        """Render instant preview of Constant or Diurnal/Two-Scale thermal profile in-tab."""
        mode = self.get_temp_bc_mode()
        if mode == "csv_lookahead":
            self.preview_lookahead_thermal_profile()
            return

        try:
            duration_hr = self._get_preview_horizon_hours()
            n_pts = max(120, min(600, int(duration_hr * 4) + 1))
            t_hr = np.linspace(0.0, duration_hr, n_pts)

            self.thermal_preview_figure.clear()
            ax1 = self.thermal_preview_figure.add_subplot(211)
            ax2 = self.thermal_preview_figure.add_subplot(212, sharex=ax1)

            if mode == "constant":
                t_in_c = np.full_like(t_hr, float(self.t_inlet_input['spinbox'].value()))
                t_out_c = np.full_like(t_hr, float(self.t_outlet_input['spinbox'].value()))
                ax1.plot(t_hr, t_in_c, color="#ff9f43", lw=1.8, label="KBA Inlet T (const)")
                ax2.plot(t_hr, t_out_c, color="#00d2d3", lw=1.8, label="HRM Outlet T (const)")
                self.last_thermal_preview = {
                    'mode': 'constant', 't_hr': t_hr, 'T_in_C': t_in_c, 'T_out_C': t_out_c
                }
            else:
                # Diurnal / Two-Scale Corridor preview via engine.thermal_model
                thermal_model, params = self._compute_diurnal_preview()
                traj = self._generate_diurnal_trajectory(thermal_model, params)
                t_sec = t_hr * 3600.0
                t_in_c = np.array([float(traj['T_in_func'](ts)) - 273.15 for ts in t_sec])
                t_out_c = np.array([float(traj['T_out_func'](ts)) - 273.15 for ts in t_sec])

                lo_in, hi_in = params['T_in_bounds_K'][0] - 273.15, params['T_in_bounds_K'][1] - 273.15
                lo_out, hi_out = params['T_out_bounds_K'][0] - 273.15, params['T_out_bounds_K'][1] - 273.15

                ax1.axhspan(lo_in, hi_in, color="#ff9f43", alpha=0.08)
                ax1.axhline(lo_in, color="#ff9f43", ls=":", lw=0.8, alpha=0.6)
                ax1.axhline(hi_in, color="#ff9f43", ls=":", lw=0.8, alpha=0.6)
                ax1.plot(t_hr, t_in_c, color="#ff9f43", lw=1.6, label="KBA T_in(t)")
                if traj.get('T_in_synoptic_func') is not None:
                    t_in_syn_c = np.array([float(traj['T_in_synoptic_func'](ts)) - 273.15 for ts in t_sec])
                    ax1.plot(t_hr, t_in_syn_c, color="#ffeaa7", lw=1.1, ls="--", alpha=0.85, label="Synoptic")

                ax2.axhspan(lo_out, hi_out, color="#00d2d3", alpha=0.08)
                ax2.axhline(lo_out, color="#00d2d3", ls=":", lw=0.8, alpha=0.6)
                ax2.axhline(hi_out, color="#00d2d3", ls=":", lw=0.8, alpha=0.6)
                ax2.plot(t_hr, t_out_c, color="#00d2d3", lw=1.6, label="HRM T_out(t)")
                if traj.get('T_out_synoptic_func') is not None:
                    t_out_syn_c = np.array([float(traj['T_out_synoptic_func'](ts)) - 273.15 for ts in t_sec])
                    ax2.plot(t_hr, t_out_syn_c, color="#81ecec", lw=1.1, ls="--", alpha=0.85, label="Synoptic")

                if params['steady_prefix_hr'] > 0:
                    ax1.axvline(params['steady_prefix_hr'], color="#a29bfe", ls="--", lw=1.0, alpha=0.8)
                    ax2.axvline(params['steady_prefix_hr'], color="#a29bfe", ls="--", lw=1.0, alpha=0.8, label="Steady Prefix")

                self.last_thermal_preview = {
                    'mode': 'diurnal', 't_hr': t_hr, 'T_in_C': t_in_c, 'T_out_C': t_out_c,
                    'params': params,
                }

            for ax, ylabel in ((ax1, "KBA (°C)"), (ax2, "HRM (°C)")):
                ax.set_facecolor("#252526")
                ax.set_ylabel(ylabel, color="#dddddd", fontsize=8)
                ax.tick_params(colors="#cccccc", labelsize=7.5)
                ax.grid(True, color="#3a3a3a", linestyle="--", linewidth=0.5)
                ax.legend(loc="upper right", fontsize=7, facecolor="#1e1e1e", edgecolor="#444444", labelcolor="#eeeeee")
                for spine in ax.spines.values():
                    spine.set_color("#444444")
            ax1.set_title("Thermal Boundary Preview", color="#ffffff", fontsize=9, fontweight="bold")
            ax2.set_xlabel("Time (hours)", color="#dddddd", fontsize=8)
            self.thermal_preview_figure.tight_layout(pad=0.6)
            self.thermal_preview_canvas.draw_idle()
        except Exception as e:
            if hasattr(self, 'output_text'):
                self.output_text.append(f"⚠️ Thermal preview error: {e}")

    def preview_lookahead_thermal_profile(self):
        """Render CSV Look-Ahead Split preview: realized telemetry (t<=t0) vs Oracle & Causal Kalman (t>t0)."""
        if getattr(self, 'thermal_scada_df', None) is None:
            # Auto-fallback to already loaded Transient Matching CSV or repo data/TRANSIENT.csv if user clicks preview
            if getattr(self, 'transient_df', None) is not None:
                self.use_transient_df_for_lookahead()
            else:
                default_csv = self.get_repo_path("data/TRANSIENT.csv") if hasattr(self, 'get_repo_path') else None
                if default_csv and os.path.exists(default_csv):
                    self.load_thermal_scada_csv_direct(default_csv)
                else:
                    if hasattr(self, 'output_text'):
                        self.output_text.append("⚠️ Please load a historical SCADA CSV first.")
                    return

        try:
            import engine.thermal_model as thermal_model
            t0_hr = float(self.lookahead_t0_spin.value())
            split = self._generate_lookahead_split(thermal_model, self.thermal_scada_df, t0_hr)

            t_all = split['t_hr']
            t_in_obs = split['T_in_obs_C']
            t_out_obs = split['T_out_obs_C']
            t_fc = split['t_fc_hr']
            t_in_fc = split['T_in_fc_C']
            t_in_lo = split['T_in_lo90_C']
            t_in_hi = split['T_in_hi90_C']
            t_out_fc = split['T_out_fc_C']
            t_out_lo = split['T_out_lo90_C']
            t_out_hi = split['T_out_hi90_C']

            hist_mask = t_all <= t0_hr + 1e-9
            fut_mask = t_all >= t0_hr - 1e-9

            self.thermal_preview_figure.clear()
            ax1 = self.thermal_preview_figure.add_subplot(211)
            ax2 = self.thermal_preview_figure.add_subplot(212, sharex=ax1)

            # KBA panel
            ax1.plot(t_all[hist_mask], t_in_obs[hist_mask], color="#ffffff", lw=1.4, label="Realized (t≤t₀)")
            ax1.plot(t_all[fut_mask], t_in_obs[fut_mask], color="#ff9f43", lw=1.2, ls="--", alpha=0.85, label="Oracle SCADA")
            ax1.plot(t_fc, t_in_fc, color="#2ecc71", lw=1.7, label="Causal Kalman")
            ax1.fill_between(t_fc, t_in_lo, t_in_hi, color="#2ecc71", alpha=0.22, label="90% PI")
            ax1.axvline(t0_hr, color="#e74c3c", ls=":", lw=1.2)

            # HRM panel
            ax2.plot(t_all[hist_mask], t_out_obs[hist_mask], color="#ffffff", lw=1.4, label="Realized (t≤t₀)")
            ax2.plot(t_all[fut_mask], t_out_obs[fut_mask], color="#00d2d3", lw=1.2, ls="--", alpha=0.85, label="Oracle SCADA")
            ax2.plot(t_fc, t_out_fc, color="#2ecc71", lw=1.7, label="Causal Kalman")
            ax2.fill_between(t_fc, t_out_lo, t_out_hi, color="#2ecc71", alpha=0.22, label="90% PI")
            ax2.axvline(t0_hr, color="#e74c3c", ls=":", lw=1.2, label=f"Origin t₀={t0_hr:.0f}h")

            for ax, ylabel in ((ax1, "KBA (°C)"), (ax2, "HRM (°C)")):
                ax.set_facecolor("#252526")
                ax.set_ylabel(ylabel, color="#dddddd", fontsize=8)
                ax.tick_params(colors="#cccccc", labelsize=7.5)
                ax.grid(True, color="#3a3a3a", linestyle="--", linewidth=0.5)
                ax.legend(loc="upper right", ncol=2, fontsize=6.5, facecolor="#1e1e1e", edgecolor="#444444", labelcolor="#eeeeee")
                for spine in ax.spines.values():
                    spine.set_color("#444444")
            ax1.set_title(
                f"CSV Look-Ahead Split (t₀ = {t0_hr:.0f} h | Active: {self.get_lookahead_source().upper()})",
                color="#ffffff", fontsize=9, fontweight="bold"
            )
            ax2.set_xlabel("Elapsed Archive Time (hours)", color="#dddddd", fontsize=8)
            self.thermal_preview_figure.tight_layout(pad=0.6)
            self.thermal_preview_canvas.draw_idle()

            # Compute post-t0 summary metrics for display
            if len(t_fc) > 0 and split.get('rmse_in_K') is not None:
                self.lookahead_metrics_label.setText(
                    f"Post-t₀ Kalman RMSE: KBA {split['rmse_in_K']:.2f} K, HRM {split['rmse_out_K']:.2f} K | "
                    f"90% PI cov: KBA {split['cov90_in']*100:.0f}%, HRM {split['cov90_out']*100:.0f}%"
                )

            self.last_thermal_preview = {'mode': 'csv_lookahead', **split}
        except Exception as e:
            if hasattr(self, 'output_text'):
                self.output_text.append(f"⚠️ Look-ahead thermal preview error: {e}")

    def _generate_diurnal_trajectory(self, thermal_model, params):
        """Adapter delegating diurnal trajectory generation to engine.thermal_model."""
        t_in_min_k, t_in_max_k = params['T_in_bounds_K']
        t_out_min_k, t_out_max_k = params['T_out_bounds_K']
        default_params = thermal_model.TwoScaleThermalParams.default_kba_hrm()
        need_center = not (
            (t_in_min_k < default_params.mu_in_K < t_in_max_k)
            and (t_out_min_k < default_params.mu_out_K < t_out_max_k)
        )
        cfg = thermal_model.TwoScaleThermalConfig(
            t_end_hr=float(params['duration_hr']),
            dt_hr=1.0,
            T_in_min_K=float(t_in_min_k),
            T_in_max_K=float(t_in_max_k),
            T_out_min_K=float(t_out_min_k),
            T_out_max_K=float(t_out_max_k),
            start_hour=float(params['start_hour']),
            steady_prefix_hr=float(params['steady_prefix_hr']),
            stochastic_scale=float(params['stochastic_scale']),
            seed=int(params['seed']),
            center_to_corridor=need_center,
        )
        model = thermal_model.TwoScaleThermalModel(params=default_params)
        traj = model.generate(cfg)
        return {
            'trajectory': traj,
            'T_in_func': traj.T_in_func,
            'T_out_func': traj.T_out_func,
            'T_in_synoptic_func': traj.T_in_synoptic_func,
            'T_out_synoptic_func': traj.T_out_synoptic_func,
        }

    def _generate_lookahead_split(self, thermal_model, df, t0_hr):
        """Adapter delegating Kalman vs Oracle look-ahead split to engine.thermal_model."""
        forecaster = thermal_model.KalmanThermalForecaster()
        fc = forecaster.forecast_from_dataframe(
            df,
            t0_hr=float(t0_hr),
            horizon_hr=None,
            confidence=0.90,
            include_oracle=True,
        )
        t_all = np.asarray(fc.t_hours, dtype=float)
        mask = np.asarray(fc.forecast_mask, dtype=bool)
        t_in_obs_c = np.asarray(fc.T_in_oracle_K, dtype=float) - 273.15
        t_out_obs_c = np.asarray(fc.T_out_oracle_K, dtype=float) - 273.15
        t_in_mean_c = np.asarray(fc.T_in_mean_K, dtype=float) - 273.15
        t_out_mean_c = np.asarray(fc.T_out_mean_K, dtype=float) - 273.15
        t_in_lo_c = np.asarray(fc.T_in_lower_90_K, dtype=float) - 273.15
        t_in_hi_c = np.asarray(fc.T_in_upper_90_K, dtype=float) - 273.15
        t_out_lo_c = np.asarray(fc.T_out_lower_90_K, dtype=float) - 273.15
        t_out_hi_c = np.asarray(fc.T_out_upper_90_K, dtype=float) - 273.15

        # Include origin point at t0 so forecast lines connect smoothly to realized history
        fc_plot_mask = mask.copy()
        if np.any(mask):
            first_fc = int(np.argmax(mask))
            if first_fc > 0:
                fc_plot_mask[first_fc - 1] = True

        rmse_in_k = None
        rmse_out_k = None
        cov90_in = None
        cov90_out = None
        if np.any(mask):
            err_in = t_in_mean_c[mask] - t_in_obs_c[mask]
            err_out = t_out_mean_c[mask] - t_out_obs_c[mask]
            rmse_in_k = float(np.sqrt(np.mean(err_in ** 2)))
            rmse_out_k = float(np.sqrt(np.mean(err_out ** 2)))
            cov90_in = float(np.mean((t_in_obs_c[mask] >= t_in_lo_c[mask]) & (t_in_obs_c[mask] <= t_in_hi_c[mask])))
            cov90_out = float(np.mean((t_out_obs_c[mask] >= t_out_lo_c[mask]) & (t_out_obs_c[mask] <= t_out_hi_c[mask])))

        return {
            'forecast': fc,
            't_hr': t_all,
            'T_in_obs_C': t_in_obs_c,
            'T_out_obs_C': t_out_obs_c,
            't_fc_hr': t_all[fc_plot_mask],
            'T_in_fc_C': t_in_mean_c[fc_plot_mask],
            'T_in_lo90_C': t_in_lo_c[fc_plot_mask],
            'T_in_hi90_C': t_in_hi_c[fc_plot_mask],
            'T_out_fc_C': t_out_mean_c[fc_plot_mask],
            'T_out_lo90_C': t_out_lo_c[fc_plot_mask],
            'T_out_hi90_C': t_out_hi_c[fc_plot_mask],
            'rmse_in_K': rmse_in_k,
            'rmse_out_K': rmse_out_k,
            'cov90_in': cov90_in,
            'cov90_out': cov90_out,
        }

    def import_boundary_csv(self, table):
        """Open file dialog to import a .csv of telemetry datetimes and setpoint values."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Boundary Conditions CSV", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not file_path:
            return
            
        self.load_boundary_from_file_direct(file_path, table)

    def load_boundary_from_file_direct(self, file_path, table):
        """
        Parse the imported CSV and inject it into the QTableWidget, converting raw
        strings to native QDateTime widgets.
        """
        try:
            import pandas as pd
            df = pd.read_csv(file_path)
            
            # Expect at least 2 columns: Datetime and Value
            if len(df.columns) < 2:
                raise ValueError("CSV must have at least 2 columns: Date/Time and Value")
            
            # Check if individual transitions are enabled for this table
            is_individual = False
            if table == self.inlet_table:
                is_individual = self.inlet_individual_check.isChecked()
            else:
                is_individual = self.outlet_individual_check.isChecked()
                
            # Clear table
            table.setRowCount(0)
            
            # Process rows
            for _, row in df.iterrows():
                row_idx = table.rowCount()
                table.insertRow(row_idx)
                
                # Column 0: Datetime
                try:
                    raw_dt = str(row.iloc[0])
                    # Try to parse with pandas to handle various formats
                    dt = pd.to_datetime(raw_dt)
                    qdt = QDateTime.fromSecsSinceEpoch(int(dt.timestamp()), Qt.TimeSpec.LocalTime)
                    self.set_datetime_cell(table, row_idx, 0, qdt)
                except Exception as e:
                    table.removeRow(row_idx)
                    raise ValueError(f"Could not parse datetime '{raw_dt}': {str(e)}")
                
                # Column 1: Value
                try:
                    val = float(row.iloc[1])
                    table.setItem(row_idx, 1, QTableWidgetItem(f"{val:.6g}"))
                except:
                    table.removeRow(row_idx)
                    raise ValueError(f"Could not parse value '{row.iloc[1]}'")
                
                # Column 2: Transition (if applicable)
                if table.columnCount() > 2:
                    if len(row) > 2:
                        try:
                            trans = float(row.iloc[2])
                            table.setItem(row_idx, 2, QTableWidgetItem(f"{trans:.6g}"))
                        except:
                            # Fallback to global if 3rd column in CSV is invalid
                            global_val = self.inlet_transition_input['spinbox'].value() if table == self.inlet_table else self.outlet_transition_input['spinbox'].value()
                            table.setItem(row_idx, 2, QTableWidgetItem(f"{global_val:.3f}"))
                    else:
                        # CSV only has 2 columns but table has 3, use global default
                        global_val = self.inlet_transition_input['spinbox'].value() if table == self.inlet_table else self.outlet_transition_input['spinbox'].value()
                        table.setItem(row_idx, 2, QTableWidgetItem(f"{global_val:.3f}"))
            
            self.output_text.append(f"✅ Imported {len(df)} rows into {('Inlet' if table == self.inlet_table else 'Outlet')} table from {os.path.basename(file_path)}")
            
            # Track file path for config export
            if table == self.inlet_table:
                self.inlet_file_path = file_path
            else:
                self.outlet_file_path = file_path
            
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to import CSV:\n\n{str(e)}")
            self.output_text.append(f"❌ CSV Import failed: {str(e)}")

    def validate_boundary_table(self, table, table_name):
        """
        Sanitize the user's tabular input. 
        Ensures temporal chronology (no time-traveling) and checks that events 
        don't extend beyond the global simulation temporal envelope.
        """
        if table.rowCount() == 0:
            raise ValueError(f"{table_name} table is empty. At least one time point is required.")
        
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        end_dt = self.end_datetime.dateTime().toPyDateTime()
        times_hr = []
        values = []
        transitions_hr = []
        event_datetimes = []
        
        has_transitions = table.columnCount() > 2
        
        for row in range(table.rowCount()):
            try:
                # Get datetime from cell
                event_dt = self.get_datetime_from_cell(table, row, 0)
                if event_dt is None:
                    raise ValueError(f"{table_name} row {row+1}: Could not read datetime")
                
                # Check if event is within simulation period
                if event_dt < start_dt:
                    raise ValueError(f"{table_name} row {row+1}: Event time ({event_dt.strftime('%Y-%m-%d %H:%M:%S')}) is before simulation start ({start_dt.strftime('%Y-%m-%d %H:%M:%S')})")
                
                if event_dt > end_dt:
                    raise ValueError(f"{table_name} row {row+1}: Event time ({event_dt.strftime('%Y-%m-%d %H:%M:%S')}) is after simulation end ({end_dt.strftime('%Y-%m-%d %H:%M:%S')})")
                
                # Convert to hours relative to simulation start
                time_delta = event_dt - start_dt
                time_hr = time_delta.total_seconds() / 3600.0
                
                # Get value from second column
                value_item = table.item(row, 1)
                if value_item is None:
                    raise ValueError(f"{table_name} row {row+1}: Missing value")
                value = float(value_item.text())
                
                # Get transition from third column if exists
                if has_transitions:
                    trans_item = table.item(row, 2)
                    if trans_item is None:
                         raise ValueError(f"{table_name} row {row+1}: Missing transition time")
                    trans_hr = float(trans_item.text())
                    transitions_hr.append(trans_hr)
                
                times_hr.append(time_hr)
                values.append(value)
                event_datetimes.append(event_dt)
                
            except (ValueError, AttributeError, TypeError) as e:
                raise ValueError(f"{table_name} row {row+1}: Invalid data - {str(e)}")
        
        # Check for duplicate times
        if len(times_hr) != len(set(times_hr)):
            raise ValueError(f"{table_name}: Duplicate time values found. Each event must have a unique time.")
        
        # Check if times are sequential (sorted)
        if len(times_hr) > 1:
            sorted_times = sorted(times_hr)
            if times_hr != sorted_times:
                # Find first out-of-order pair
                for i in range(len(times_hr) - 1):
                    if times_hr[i] > times_hr[i+1]:
                        raise ValueError(
                            f"{table_name}: Times are not sequential. "
                            f"Row {i+1} ({event_datetimes[i].strftime('%Y-%m-%d %H:%M:%S')}) comes after "
                            f"row {i+2} ({event_datetimes[i+1].strftime('%Y-%m-%d %H:%M:%S')}). "
                            f"Please sort events chronologically."
                        )
        
        if has_transitions:
            return np.array(times_hr), np.array(values), np.array(transitions_hr)
        return np.array(times_hr), np.array(values), None

    def set_datetime_cell(self, table, row, col, datetime_value):
        """Helper to embed an interactive QDateTimeEdit widget inside a generic table cell."""
        datetime_widget = QDateTimeEdit()
        datetime_widget.setDateTime(datetime_value)
        datetime_widget.setCalendarPopup(True)
        datetime_widget.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        datetime_widget.setStyleSheet("""
            QDateTimeEdit {
                background-color: #3a3a3a;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 2px;
            }
        """)
        table.setCellWidget(row, col, datetime_widget)

    def get_datetime_from_cell(self, table, row, col):
        """Helper to safely extract the PyDateTime object from the table cell widget."""
        widget = table.cellWidget(row, col)
        if isinstance(widget, QDateTimeEdit):
            return widget.dateTime().toPyDateTime()
        else:
            # Fallback: try to parse from text
            item = table.item(row, col)
            if item:
                try:
                    # Try parsing as datetime string
                    text = item.text()
                    return datetime.fromisoformat(text.replace(' ', 'T'))
                except:
                    # If that fails, try as hours offset from start
                    hours = float(item.text())
                    start_dt = self.start_datetime.dateTime().toPyDateTime()
                    return start_dt + timedelta(hours=hours)
        return None

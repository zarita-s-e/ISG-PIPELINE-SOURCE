# ==============================================================================
# SIMULATION TAB MIXIN
# ------------------------------------------------------------------------------
# Governs the global parameters of the integration regime. Defines initial boundary 
# conditions, absolute/relative error tolerances for the implicit ODE solver, and 
# establishes safety trip logic limits for emergency shutdowns.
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
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.optimize import minimize_scalar
import engine as ISG
from engine.utils import normalize_composition, NumpyEncoder

class SimulationTabMixin:
    """
    A GUI mixin class for controlling core numerical ODE solver parameters and 
    steady-state initial conditions.
    """
    
    def create_simulation_tab(self):
        """Create simulation settings tab (Merged with Initial Steady State Conditions)."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 10, 12, 10)  # Add margins
        layout.setSpacing(10)  # Add spacing between groups
        
        # 1. Initial Steady State Conditions (formerly Operating Conditions)
        op_group = QGroupBox("Initial Steady State Conditions")
        op_form_layout = QVBoxLayout()
        op_form_layout.setSpacing(5)

        # Mass flow (initial guess)
        self.mass_flow_input = self.create_input_row(
            "Mass Flow (kg/s):", 160.0, 0.1, 1000.0, 2,
            "Initial guess for steady-state mass flow"
        )
        op_form_layout.addLayout(self.mass_flow_input['layout'])

        # Inlet pressure (barg)
        self.p_inlet_input = self.create_input_row(
            "Inlet Pressure (barg):", 69.0, -50.0, 200.0, 2,
            "Inlet pressure (gauge) in bar. Will be converted to absolute Pa when running the sim."
        )
        op_form_layout.addLayout(self.p_inlet_input['layout'])

        # Outlet pressure (barg)
        self.p_outlet_input = self.create_input_row(
            "Outlet Pressure (barg):", 62.0, -50.0, 200.0, 2,
            "Outlet pressure (gauge) in bar. Will be converted to absolute Pa when running the sim."
        )
        op_form_layout.addLayout(self.p_outlet_input['layout'])

        # Initial Inlet Temperature (°C)
        self.t_inlet_input = self.create_input_row(
            "Initial Inlet Temp (°C):", 25.0, -100.0, 500.0, 2,
            "Inlet temperature at t=0 in °C. Will be converted to K when running the sim."
        )
        op_form_layout.addLayout(self.t_inlet_input['layout'])

        # Initial Outlet Temperature (°C)
        self.t_outlet_input = self.create_input_row(
            "Initial Outlet Temp (°C):", 15.0, -100.0, 500.0, 2,
            "Outlet temperature at t=0 in °C. Will be converted to K when running the sim."
        )
        op_form_layout.addLayout(self.t_outlet_input['layout'])

        op_group.setLayout(op_form_layout)
        layout.addWidget(op_group)

        # 2. Time settings group
        time_group = QGroupBox("Time Settings")
        time_layout = QVBoxLayout()
        
        # Simulation start date/time - use consistent layout with other inputs
        start_layout = QHBoxLayout()
        start_layout.setSpacing(15)  # Match spacing of other inputs
        start_label = QLabel("Simulation Start Date/Time:")
        start_label.setMinimumWidth(200)  # Match width of other labels
        start_label.setStyleSheet("color: #ffffff;")
        self.start_datetime = QDateTimeEdit()
        self.start_datetime.setDateTime(QDateTime.currentDateTime())
        self.start_datetime.setCalendarPopup(True)
        self.start_datetime.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.start_datetime.setToolTip("Starting date and time for the simulation")
        self.start_datetime.dateTimeChanged.connect(self.on_datetime_changed)
        self.start_datetime.setFixedWidth(185)
        self.start_datetime.setAlignment(Qt.AlignmentFlag.AlignRight)
        start_layout.addWidget(start_label)
        start_layout.addWidget(self.start_datetime)
        start_layout.addStretch()  # Push to left like other inputs
        time_layout.addLayout(start_layout)
        
        # Simulation end date/time - use consistent layout
        end_layout = QHBoxLayout()
        end_layout.setSpacing(15)  # Match spacing of other inputs
        end_label = QLabel("Simulation End Date/Time:")
        end_label.setMinimumWidth(200)  # Match width of other labels
        end_label.setStyleSheet("color: #ffffff;")
        self.end_datetime = QDateTimeEdit()
        # Default: 9 hours from now
        default_end = QDateTime.currentDateTime().addSecs(9 * 3600)
        self.end_datetime.setDateTime(default_end)
        self.end_datetime.setCalendarPopup(True)
        self.end_datetime.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.end_datetime.setToolTip("Ending date and time for the simulation")
        self.end_datetime.dateTimeChanged.connect(self.on_datetime_changed)
        self.end_datetime.setFixedWidth(185)
        self.end_datetime.setAlignment(Qt.AlignmentFlag.AlignRight)
        end_layout.addWidget(end_label)
        end_layout.addWidget(self.end_datetime)
        end_layout.addStretch()  # Push to left like other inputs
        time_layout.addLayout(end_layout)
        
        # Display total simulation time - calculate initial value
        initial_duration = 9.0  # Default 9 hours
        self.simulation_duration_label = QLabel(f"Total Duration: {initial_duration:.2f} hours")
        self.simulation_duration_label.setStyleSheet("color: #00ff00; font-weight: bold; padding: 5px;")
        self.simulation_duration_label.setToolTip("Total simulation duration calculated from start and end date/time")
        time_layout.addWidget(self.simulation_duration_label)
        
        # Update duration label immediately
        self.on_datetime_changed()
        
        self.max_step_input = self.create_input_row(
            "Max Time Step (s):", 120.0, 1.0, 3600.0, 1,
            "Maximum time step for ODE solver"
        )
        time_layout.addLayout(self.max_step_input['layout'])
        
        time_group.setLayout(time_layout)
        layout.addWidget(time_group)
        
        # 3. Safety & Simulation Limits (New Section)
        safety_group = QGroupBox("Safety && Simulation Limits")
        safety_layout = QVBoxLayout()

        # Outlet Min Trip Pressure (formerly HRM Trip Pressure)
        self.hrm_trip_pressure_input = self.create_input_row(
            "Outlet Min Trip Pressure (barg):", 40.0, 0.0, 200.0, 2,
            "Minimum pressure allowed at outlet before HRM trip occurs (gauge pressure in bar)"
        )
        safety_layout.addLayout(self.hrm_trip_pressure_input['layout'])
        
        safety_group.setLayout(safety_layout)
        layout.addWidget(safety_group)

        # 4. Solver Method, Spatial Thermal Closure & Tolerances
        tol_group = QGroupBox("Solver && Spatial Thermal Settings")
        tol_layout = QVBoxLayout()
        tol_layout.setSpacing(6)

        # ODE Solver Method dropdown (mapped to SimulationConfig.method)
        solver_layout = QHBoxLayout()
        solver_layout.setSpacing(15)
        solver_label = QLabel("ODE Solver Method:")
        solver_label.setMinimumWidth(200)
        solver_label.setToolTip(
            "Select time-integration scheme mapped to SimulationConfig.method.\n"
            "RK45: Explicit Runge-Kutta (fast for N <= 40).\n"
            "BDF / Radau: Implicit sparse-Jacobian stiff solvers (superior scaling for N >= 80)."
        )
        self.solver_method_combo = QComboBox()
        self.solver_method_combo.addItem("RK45 (Explicit)", "RK45")
        self.solver_method_combo.addItem("BDF (Implicit Sparse)", "BDF")
        self.solver_method_combo.addItem("Radau (Implicit Sparse)", "Radau")
        self.solver_method_combo.setCurrentIndex(0)
        self.solver_method_combo.setFixedWidth(240)
        self.solver_method_combo.setToolTip(solver_label.toolTip())
        solver_layout.addWidget(solver_label)
        solver_layout.addWidget(self.solver_method_combo)
        solver_layout.addStretch()
        tol_layout.addLayout(solver_layout)

        # Spatial Thermal Closure selector (mapped to SimulationConfig.thermal_mode)
        thermal_layout = QHBoxLayout()
        thermal_layout.setSpacing(15)
        thermal_label = QLabel("Spatial Thermal Closure:")
        thermal_label.setMinimumWidth(200)
        thermal_label.setToolTip(
            "Select axial temperature coupling mapped to SimulationConfig.thermal_mode.\n"
            "pchip_instant: Instantaneous PCHIP interpolation from KBA/HRM endpoints (baseline).\n"
            "pchip_damped_buried: Buried-pipe interior nodes driven by 24h low-pass / synoptic component."
        )
        self.thermal_mode_combo = QComboBox()
        self.thermal_mode_combo.addItem("Instantaneous PCHIP (pchip_instant)", "pchip_instant")
        self.thermal_mode_combo.addItem("Buried-Pipe Damped (pchip_damped_buried)", "pchip_damped_buried")
        self.thermal_mode_combo.setCurrentIndex(0)
        self.thermal_mode_combo.setFixedWidth(340)
        self.thermal_mode_combo.setToolTip(thermal_label.toolTip())
        thermal_layout.addWidget(thermal_label)
        thermal_layout.addWidget(self.thermal_mode_combo)
        thermal_layout.addStretch()
        tol_layout.addLayout(thermal_layout)

        # Create tolerance inputs using helper for consistent styling
        rtol_row = self.create_input_row(
            "Relative Tolerance:", 1e-5, 1e-8, 1e-2, 8,
            "Relative tolerance for ODE solver"
        )
        self.rtol_input = rtol_row['spinbox']
        self.rtol_input.setSingleStep(1e-6)
        tol_layout.addLayout(rtol_row['layout'])
        
        atol_row = self.create_input_row(
            "Absolute Tolerance:", 1e-5, 1e-8, 1e-2, 8,
            "Absolute tolerance for ODE solver"
        )
        self.atol_input = atol_row['spinbox']
        self.atol_input.setSingleStep(1e-6)
        tol_layout.addLayout(atol_row['layout'])
        
        tol_group.setLayout(tol_layout)
        layout.addWidget(tol_group)
        
        # 5. Optimization settings group
        opt_group = QGroupBox("Performance Optimizations")
        opt_layout = QVBoxLayout()
        
        self.use_cache_check = QCheckBox("Use LRU Cache for Friction Factor")
        self.use_cache_check.setChecked(True)
        self.use_cache_check.setToolTip("Cache friction factor calculations (faster)")
        opt_layout.addWidget(self.use_cache_check)
        
        opt_group.setLayout(opt_layout)
        layout.addWidget(opt_group)
        
        layout.addStretch()
        return widget

    def get_solver_method(self) -> str:
        """Return canonical solver method string ('RK45', 'BDF', or 'Radau')."""
        if hasattr(self, 'solver_method_combo') and self.solver_method_combo is not None:
            data = self.solver_method_combo.currentData()
            if data:
                return str(data)
        return "RK45"

    def set_solver_method(self, method: str) -> None:
        """Select ODE solver method in combo box (defaults to RK45 if unrecognized)."""
        if not hasattr(self, 'solver_method_combo') or self.solver_method_combo is None:
            return
        target = str(method or "RK45").strip().lower()
        for idx in range(self.solver_method_combo.count()):
            if str(self.solver_method_combo.itemData(idx)).lower() == target:
                self.solver_method_combo.setCurrentIndex(idx)
                return
        self.solver_method_combo.setCurrentIndex(0)

    def get_thermal_mode(self) -> str:
        """Return canonical spatial thermal closure ('pchip_instant' or 'pchip_damped_buried')."""
        if hasattr(self, 'thermal_mode_combo') and self.thermal_mode_combo is not None:
            data = self.thermal_mode_combo.currentData()
            if data:
                return str(data)
        return "pchip_instant"

    def set_thermal_mode(self, mode: str) -> None:
        """Select spatial thermal closure mode in combo box (defaults to pchip_instant)."""
        if not hasattr(self, 'thermal_mode_combo') or self.thermal_mode_combo is None:
            return
        target = str(mode or "pchip_instant").strip().lower()
        for idx in range(self.thermal_mode_combo.count()):
            if str(self.thermal_mode_combo.itemData(idx)).lower() == target:
                self.thermal_mode_combo.setCurrentIndex(idx)
                return
        self.thermal_mode_combo.setCurrentIndex(0)

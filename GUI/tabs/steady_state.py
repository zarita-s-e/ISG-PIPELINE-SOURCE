# ==============================================================================
# STEADY STATE MATCHING TAB MIXIN
# ------------------------------------------------------------------------------
# Solves a reverse optimization problem: given observed DCS parameters (Pressures, 
# flows, temperatures), find the absolute pipeline roughness `k` that minimizes the 
# residual error between empirical and predicted physical behaviour.
# ==============================================================================

from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import os
import pandas as pd
from GUI.threads import SteadyStateMatchingThread
import numpy as np

class SteadyStateMatchingTabMixin:
    """
    A GUI mixin class for the Steady State roughness calibration algorithm.
    Spawns `SteadyStateMatchingThread` to avoid blocking the main UI thread during
    expensive optimizations.
    """
    
    def create_steady_state_matching_tab(self):
        """Create steady state matching tab for optimizing roughness."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        info = QLabel("💡 Enter multiple historical steady state operating conditions.\n"
                      "The model will find the pipe roughness that minimizes the error between predicted and measured outlet pressures.")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        data_group = QGroupBox("Steady State Operating Data")
        data_layout = QVBoxLayout()
        
        # Data table
        self.ss_matching_table = QTableWidget(1, 5)
        self.ss_matching_table.setHorizontalHeaderLabels([
            "Mass Flow (kg/s)", "Inlet Pressure (barg)", "Outlet Pressure (barg)", 
            "Inlet Temp (°C)", "Outlet Temp (°C)"
        ])
        self.ss_matching_table.verticalHeader().setVisible(False)
        self.ss_matching_table.setMinimumHeight(200)
        self.ss_matching_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        # Initialize with sample data
        sample_data = [
            [114.0, 70.05, 67.77, 46.0, 17.86],
        ]
        for i, row in enumerate(sample_data):
            for j, val in enumerate(row):
                self.ss_matching_table.setItem(i, j, QTableWidgetItem(str(val)))
                
        data_layout.addWidget(self.ss_matching_table)
        
        # Table control buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(15)
        
        self.ss_add_btn = QPushButton("➕  Add Row")
        self.ss_add_btn.clicked.connect(lambda: self.add_table_row(self.ss_matching_table))
        
        self.ss_remove_btn = QPushButton("➖  Remove Row")
        self.ss_remove_btn.clicked.connect(lambda: self.remove_table_row(self.ss_matching_table))
        
        self.ss_clear_btn = QPushButton("🗑️  Clear All")
        self.ss_clear_btn.clicked.connect(lambda: self.clear_table(self.ss_matching_table))
        
        btn_layout.addWidget(self.ss_add_btn)
        btn_layout.addWidget(self.ss_remove_btn)
        btn_layout.addWidget(self.ss_clear_btn)
        btn_layout.addStretch()
        
        data_layout.addLayout(btn_layout)
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Results & Execution group
        exec_group = QGroupBox("Calibration Settings")
        exec_layout = QVBoxLayout()
        
        # Optimization settings
        settings_layout = QHBoxLayout()
        
        # Lower bound
        settings_layout.addSpacing(15)
        settings_layout.addWidget(QLabel("Lower Bound (mm):"))
        self.ss_lower_bound = QDoubleSpinBox()
        self.ss_lower_bound.setRange(0.0001, 100.0)
        self.ss_lower_bound.setDecimals(4)
        self.ss_lower_bound.setValue(0.04)
        settings_layout.addWidget(self.ss_lower_bound)
        
        # Upper bound
        settings_layout.addSpacing(15)
        settings_layout.addWidget(QLabel("Upper Bound (mm):"))
        self.ss_upper_bound = QDoubleSpinBox()
        self.ss_upper_bound.setRange(0.0001, 100.0)
        self.ss_upper_bound.setDecimals(4)
        self.ss_upper_bound.setValue(0.08)
        settings_layout.addWidget(self.ss_upper_bound)
        
        # Max iter
        settings_layout.addSpacing(15)
        settings_layout.addWidget(QLabel("Max Iter:"))
        self.ss_maxiter = QSpinBox()
        self.ss_maxiter.setRange(10, 10000)
        self.ss_maxiter.setValue(50)
        settings_layout.addWidget(self.ss_maxiter)
        
        # Solver tolerance
        settings_layout.addSpacing(15)
        settings_layout.addWidget(QLabel("Tolerance:"))
        self.ss_xatol = QDoubleSpinBox()
        self.ss_xatol.setRange(1e-9, 1e-2)
        self.ss_xatol.setDecimals(8)
        self.ss_xatol.setValue(1e-6)
        self.ss_xatol.setToolTip("Absolute tolerance in roughness (meters) for convergence")
        settings_layout.addWidget(self.ss_xatol)
        
        exec_layout.addLayout(settings_layout)
        
        exec_layout.addSpacing(15)
        
        self.ss_run_btn = QPushButton("⚙️ Calibrate Roughness")
        self.ss_run_btn.setStyleSheet("""
            QPushButton { background-color: #2d7a2d; font-weight: bold; font-size: 11pt; padding: 10px; }
            QPushButton:hover { background-color: #3a9a3a; }
            QPushButton:disabled { background-color: #2a4a2a; color: #888888; }
        """)
        self.ss_run_btn.clicked.connect(self.run_steady_state_matching)
        exec_layout.addWidget(self.ss_run_btn)
        
        # Status and results labels
        self.ss_status_label = QLabel("Ready")
        self.ss_status_label.setStyleSheet("color: #dcdcdc; font-style: italic;")
        exec_layout.addWidget(self.ss_status_label)
        
        res_layout = QHBoxLayout()
        
        self.ss_result_roughness = QLabel("")
        self.ss_result_roughness.setStyleSheet("font-size: 11pt; font-weight: bold; color: #00ff00;")
        self.ss_result_roughness.hide()
        res_layout.addWidget(self.ss_result_roughness)
        
        self.ss_result_error = QLabel("")
        self.ss_result_error.setStyleSheet("font-size: 11pt; color: #00ff00;")
        self.ss_result_error.hide()
        res_layout.addWidget(self.ss_result_error)
        
        exec_layout.addLayout(res_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        
        return widget

    def run_steady_state_matching(self):
        """Extract data from QTableWidget and invoke the SteadyStateMatchingThread."""
        # Parse data
        data_rows = []
        for row in range(self.ss_matching_table.rowCount()):
            try:
                flow = float(self.ss_matching_table.item(row, 0).text())
                p_in = float(self.ss_matching_table.item(row, 1).text())
                p_out = float(self.ss_matching_table.item(row, 2).text())
                T_in = float(self.ss_matching_table.item(row, 3).text())
                T_out = float(self.ss_matching_table.item(row, 4).text())
                data_rows.append({
                    'flow': flow, 'p_in': p_in, 'p_out': p_out, 
                    'T_in': T_in, 'T_out': T_out
                })
            except (ValueError, AttributeError):
                continue # Skip empty or invalid rows
                
        if not data_rows:
            QMessageBox.warning(self, "Invalid Data", "Please enter at least one valid row of data.")
            return
        
        # Input validation
        warnings = []
        for i, row in enumerate(data_rows):
            if row['flow'] <= 0:
                warnings.append(f"Row {i+1}: Mass flow must be positive (got {row['flow']})")
            if row['p_in'] <= row['p_out']:
                warnings.append(f"Row {i+1}: Inlet pressure ({row['p_in']:.2f}) must be greater than outlet pressure ({row['p_out']:.2f})")
            T_in_K = row['T_in'] + 273.15
            T_out_K = row['T_out'] + 273.15
            if T_in_K < 293 or T_in_K > 323:
                warnings.append(f"Row {i+1}: Inlet temp {row['T_in']:.1f}°C ({T_in_K:.0f} K) outside PVT range [293-323 K]")
            if T_out_K < 293 or T_out_K > 323:
                warnings.append(f"Row {i+1}: Outlet temp {row['T_out']:.1f}°C ({T_out_K:.0f} K) outside PVT range [293-323 K]")
        
        if warnings:
            msg = "Data validation warnings:\n\n" + "\n".join(warnings) + "\n\nProceed anyway?"
            reply = QMessageBox.warning(self, "Data Validation", msg, 
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.No:
                return
            
        # Get config
        try:
            config = self.get_config_dict()
        except ValueError as e:
            QMessageBox.critical(self, "Configuration Error", str(e))
            return
            
        opt_settings = {
            'lower_bound_m': self.ss_lower_bound.value() / 1000.0,
            'upper_bound_m': self.ss_upper_bound.value() / 1000.0,
            'maxiter': self.ss_maxiter.value(),
            'xatol': self.ss_xatol.value()
        }
        
        if opt_settings['lower_bound_m'] >= opt_settings['upper_bound_m']:
            QMessageBox.warning(self, "Invalid Bounds", "Lower bound must be strictly less than upper bound.")
            return

        # UI updates
        self.ss_run_btn.setEnabled(False)
        self.ss_status_label.setText("Starting calibration...")
        self.ss_status_label.setStyleSheet("color: #ffaa00;")
        self.ss_result_roughness.hide()
        self.ss_result_error.hide()
        
        self.ss_thread = SteadyStateMatchingThread(data_rows, config, opt_settings)
        self.ss_thread.progress.connect(lambda msg: self.ss_status_label.setText(msg))
        self.ss_thread.debug_log.connect(lambda msg: self.output_text.append(msg))
        self.ss_thread.finished.connect(self.on_ss_optimization_finished)
        self.ss_thread.error.connect(self.on_ss_optimization_error)
        self.ss_thread.start()
        
    def on_ss_optimization_finished(self, results):
        """Callback for thread completion. Injects optimized roughness back into the UI."""
        self.ss_run_btn.setEnabled(True)
        if results['success']:
            r_mm = results['optimal_roughness_mm']
            self.ss_status_label.setText("Calibration completed successfully!")
            self.ss_status_label.setStyleSheet("color: #00ff00;")
            self.ss_result_roughness.setText(f"Calibrated Roughness: {r_mm:.4f} mm")
            self.ss_result_error.setText(f"Mean Flow Error: {results['mae_mf']:.3f} kg/s")
            self.ss_result_roughness.show()
            self.ss_result_error.show()
            
            # Store results for export
            self.ss_matching_results = {
                'optimal_roughness_mm': r_mm,
                'mae_mf': results['mae_mf']
            }
            
            # Auto-update the pipeline config tab roughness
            self.roughness_input['spinbox'].setValue(r_mm)
            
            # Show a green label indicating an update occurred
            if not hasattr(self, 'roughness_updated_label'):
                self.roughness_updated_label = QLabel(" (Automatically Updated by Matching Tab)")
                self.roughness_updated_label.setStyleSheet("color: #00ff00; font-weight: bold; font-style: italic;")
                self.roughness_input['layout'].addWidget(self.roughness_updated_label)
            else:
                self.roughness_updated_label.show()
        else:
            self.ss_status_label.setText("Calibration failed.")
            self.ss_status_label.setStyleSheet("color: #ff0000;")
            
    def on_ss_optimization_error(self, err_msg):
        """Callback for thread failure."""
        self.ss_run_btn.setEnabled(True)
        self.ss_status_label.setText("Calibration error encountered.")
        self.ss_status_label.setStyleSheet("color: #ff0000;")
        QMessageBox.critical(self, "Calibration Error", err_msg)

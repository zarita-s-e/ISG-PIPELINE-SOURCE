# ==============================================================================
# TRANSIENT MATCHING TAB MIXIN
# ------------------------------------------------------------------------------
# Processes empirical transient DCS datasets against theoretical PDE Linepack 
# derivatives to isolate the non-ideal Capacitance Coefficient (k_c) and mass 
# conservation drift. Allows the user to construct a 'tuned' transient simulator.
# ==============================================================================

from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import os
import pandas as pd
from GUI.threads import TransientMatchingThread
import numpy as np

class TransientMatchingTabMixin:
    """
    A GUI mixin class for calibrating non-steady state transient dynamics.
    Utilizes the custom TransientMatchingThread.
    """
    
    def create_transient_matching_tab(self):
        """Create transient matching tab for calibrated k_c and inlet drift against theoretical linepack."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        info = QLabel("💡 Upload transient DCS data to calibrate k_c and inlet drift against theoretical linepack (Calibrated model).")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Data Input Group
        data_group = QGroupBox("DCS Data Input")
        data_layout = QVBoxLayout()
        
        # Add table first
        # Preview Table
        self.tm_table = QTableWidget(0, 7)
        self.tm_table.setHorizontalHeaderLabels([
            "Date", "Inlet Mass Flow (kg/s)", "Inlet Pressure (barg)", "Inlet Temp (°C)", 
            "Outlet Mass Flow (kg/s)", "Outlet Pressure (barg)", "Outlet Temp (°C)"
        ])
        self.tm_table.verticalHeader().setVisible(False)
        self.tm_table.setMinimumHeight(150)
        self.tm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tm_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        data_layout.addWidget(self.tm_table)
        
        data_layout.addSpacing(10)
        
        # Move buttons and status below table
        file_btn_layout = QHBoxLayout()
        self.tm_load_csv_btn = QPushButton("📂 Load DCS CSV")
        self.tm_load_csv_btn.clicked.connect(self.load_transient_csv)
        self.tm_clear_data_btn = QPushButton("🗑️ Clear Data")
        self.tm_clear_data_btn.clicked.connect(self.clear_transient_data)
        
        self.tm_status_label = QLabel("Status: No data loaded")
        self.tm_status_label.setStyleSheet("color: #aaa; font-style: italic;")
        
        file_btn_layout.addWidget(self.tm_load_csv_btn)
        file_btn_layout.addWidget(self.tm_clear_data_btn)
        file_btn_layout.addStretch()
        data_layout.addLayout(file_btn_layout)
        
        data_layout.addSpacing(5)
        
        status_layout = QHBoxLayout()
        status_layout.addWidget(self.tm_status_label)
        
        self.tm_data_summary = QLabel("")
        self.tm_data_summary.setStyleSheet("color: #00ff00; font-size: 9pt;")
        status_layout.addWidget(self.tm_data_summary)
        status_layout.addStretch()
        data_layout.addLayout(status_layout)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Execution & Results
        exec_group = QGroupBox("Calibration Settings")
        exec_layout = QVBoxLayout()
        
        exec_layout.addSpacing(15)
        
        # Add spatial segments control
        seg_layout = QHBoxLayout()
        seg_layout.addWidget(QLabel("Number of Spatial Segments:"))
        self.tm_segments_spin = QSpinBox()
        self.tm_segments_spin.setRange(10, 500)
        self.tm_segments_spin.setValue(50)
        self.tm_segments_spin.setSingleStep(10)
        seg_layout.addWidget(self.tm_segments_spin)
        seg_layout.addStretch()
        exec_layout.addLayout(seg_layout)
        
        exec_layout.addSpacing(10)
        
        self.tm_run_btn = QPushButton("⚙️ Run Calibration")
        self.tm_run_btn.setStyleSheet("""
            QPushButton { background-color: #2d7a2d; font-weight: bold; font-size: 11pt; padding: 10px; }
            QPushButton:hover { background-color: #3a9a3a; }
            QPushButton:disabled { background-color: #2a4a2a; color: #888888; }
        """)
        self.tm_run_btn.clicked.connect(self.run_transient_matching)
        exec_layout.addWidget(self.tm_run_btn)
        
        self.tm_exec_status = QLabel("Ready")
        self.tm_exec_status.setStyleSheet("color: #dcdcdc; font-style: italic;")
        exec_layout.addWidget(self.tm_exec_status)
        
        exec_layout.addSpacing(15) # Vertical padding after status label
        
        # Results grid: 1 row, 4 columns for full width
        res_grid = QGridLayout()
        res_grid.addWidget(QLabel("Calibrated Model (Capacitance Coefficient K):"), 0, 0)
        self.tm_res_cal = QLabel("")
        res_grid.addWidget(self.tm_res_cal, 0, 1)

        res_grid.addWidget(QLabel("Drift (for inlet correction):"), 0, 2)
        self.tm_res_drift = QLabel("")
        res_grid.addWidget(self.tm_res_drift, 0, 3)
        
        # Make result labels expand to take space
        res_grid.setColumnStretch(1, 1)
        res_grid.setColumnStretch(3, 1)

        exec_layout.addLayout(res_grid)
        
        exec_layout.addSpacing(15)
        
        # Apply logic: checkboxes first, then value field last
        apply_layout = QHBoxLayout()

        self.tm_enable_kc_cb = QCheckBox("Enable Capacitance Coefficient K")
        self.tm_enable_kc_cb.setChecked(False)
        self.tm_enable_kc_cb.stateChanged.connect(self.on_kc_enable_changed)
        apply_layout.addWidget(self.tm_enable_kc_cb)

        self.tm_enable_drift_cb = QCheckBox("Enable inlet drift correction in simulation")
        self.tm_enable_drift_cb.setChecked(False)
        apply_layout.addWidget(self.tm_enable_drift_cb)

        apply_layout.addWidget(QLabel("Capacitance Coefficient K:"))
        self.tm_val_box = QDoubleSpinBox()
        self.tm_val_box.setDecimals(4)
        self.tm_val_box.setRange(0.01, 10.0)
        self.tm_val_box.setValue(1.0)
        self.tm_val_box.setSingleStep(0.01)
        self.tm_val_box.setEnabled(True)
        apply_layout.addWidget(self.tm_val_box)

        exec_layout.addLayout(apply_layout)
        
        exec_layout.addSpacing(15)  # Vertical padding between checkboxes/inputs and buttons
        
        # Plots & Import/Export: Evenly spaced taking full width
        tools_layout = QHBoxLayout()
        self.tm_view_plots_btn = QPushButton("🔍 View Diagnostic Plots")
        self.tm_view_plots_btn.clicked.connect(self.view_kc_plots)
        self.tm_view_plots_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_view_plots_btn, 1) # Adding stretch factor 1
        
        self.tm_export_btn = QPushButton("💾 Export Calibrated Model")
        self.tm_export_btn.clicked.connect(self.export_kc_model)
        self.tm_export_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_export_btn, 1) # Adding stretch factor 1
        
        self.tm_import_btn = QPushButton("📥 Import Calibrated Model")
        self.tm_import_btn.clicked.connect(self.import_kc_model)
        tools_layout.addWidget(self.tm_import_btn, 1) # Adding stretch factor 1
        
        exec_layout.addLayout(tools_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        
        self.transient_df = None
        self.tm_html_path = None
        self.tm_models = None
        self.tm_calibrated_model = None
        
        return widget

    def load_transient_csv(self):
        """Prompt user for empirical transient dataset."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Load DCS CSV", self.get_repo_path("data"), "CSV Files (*.csv)")
        if not file_path: return
        self.load_transient_csv_direct(file_path)

    def load_transient_csv_direct(self, file_path, df=None):
        """Parse and validate transient DCS data, asserting required columns."""
        import pandas as pd
        try:
            if df is None:
                df = pd.read_csv(file_path, parse_dates=['DATE'])
                df.columns = df.columns.str.strip()
            req = ["DATE", "INLET Q", "INLET P", "INLET T", "OUTLET Q", "OUTLET P", "OUTLET T"]
            for col in req:
                if col not in df.columns:
                    raise ValueError(f"Missing column: {col}")
                    
            self.transient_df = df
            self.tm_file_path = file_path
            self.tm_status_label.setText("Status: Data Loaded  ✔  ")
            self.tm_status_label.setStyleSheet("color: #00ff00;")
            self.tm_data_summary.setText(f"Records: {len(df)} | Span: {df['DATE'].iloc[0]} → {df['DATE'].iloc[-1]}")
            if hasattr(self, 'output_text'):
                self.output_text.append(f"✅ Imported {len(df)} rows into Transient table from {os.path.basename(file_path)}\n")
            
            preview = df.head(20)
            self.tm_table.setRowCount(len(preview))
            for i, row in preview.iterrows():
                self.tm_table.setItem(i, 0, QTableWidgetItem(str(row["DATE"])))
                self.tm_table.setItem(i, 1, QTableWidgetItem(f"{row['INLET Q']:.2f}"))
                self.tm_table.setItem(i, 2, QTableWidgetItem(f"{row['INLET P']:.2f}"))
                self.tm_table.setItem(i, 3, QTableWidgetItem(f"{row['INLET T']:.2f}"))
                self.tm_table.setItem(i, 4, QTableWidgetItem(f"{row['OUTLET Q']:.2f}"))
                self.tm_table.setItem(i, 5, QTableWidgetItem(f"{row['OUTLET P']:.2f}"))
                self.tm_table.setItem(i, 6, QTableWidgetItem(f"{row['OUTLET T']:.2f}"))
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load CSV: {e}")

    def clear_transient_data(self):
        """Reset transient data state."""
        self.transient_df = None
        self.tm_table.setRowCount(0)
        self.tm_status_label.setText("Status: No data loaded")
        self.tm_status_label.setStyleSheet("color: #aaa;")
        self.tm_data_summary.setText("")

    def run_transient_matching(self):
        """Launch the background TransientMatchingThread to solve for k_c."""
        if self.transient_df is None:
            QMessageBox.warning(self, "No Data", "Please load DCS CSV first.")
            return
        try:
            config = self.get_config_dict()
            config['n_segments'] = self.tm_segments_spin.value()
        except ValueError as e:
            QMessageBox.critical(self, "Config Error", str(e))
            return
        if self.pvt_file_path is None:
            QMessageBox.warning(self, "No PVT File", "Please load a PVT lookup table in the Fluid tab.")
            return

        self.tm_run_btn.setEnabled(False)
        self.tm_exec_status.setText("Running calibration...")
        self.tm_exec_status.setStyleSheet("color: #ffaa00;")

        self.tm_thread = TransientMatchingThread(self.transient_df, config)
        self.tm_thread.progress.connect(lambda msg: self.tm_exec_status.setText(msg))
        self.tm_thread.debug_log.connect(lambda msg: self.output_text.append(msg))
        self.tm_thread.finished.connect(self.on_tm_finished)
        self.tm_thread.error.connect(self.on_tm_error)
        self.tm_thread.start()

    def on_tm_finished(self, res):
        """Callback on successful calibration. Parses models and updates UI."""
        self.tm_run_btn.setEnabled(True)
        self.tm_exec_status.setText("Calibration complete  ✔  ")
        self.tm_exec_status.setStyleSheet("color: #00ff00;")
        self.tm_view_plots_btn.setEnabled(True)
        self.tm_export_btn.setEnabled(True)
        
        self.tm_models = res['models']
        self.tm_html_path = self.tm_models.get('html_path')

        m = self.tm_models['calibrated']
        self.tm_calibrated_model = m

        kc_coeff = m['kc_mean'] if abs(m['kc_mean']) > 0.001 else 1.0
        self.tm_res_cal.setText(
            f"k_c = {kc_coeff:.4f} | R² = {m['r2']:.4f} | RMSE = {m['rmse']/1000:.1f}t"
        )
        self.tm_res_cal.setStyleSheet("color: #00ff00; font-weight: bold;")

        self.tm_res_drift.setText(
            f"b = {m['drift_kg_per_h']:.2f} kg/h | eps_inlet = {m['eps_inlet_kg_per_s']:.4f} kg/s"
        )
        self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")

        # Update capacitance coefficient (k_c) - user can override this value
        kc_mean = float(m['kc_mean'])
        correction = kc_mean if abs(kc_mean) > 0.001 else 1.0
        self.tm_val_box.setValue(correction)

        # Auto-enable drift checkbox after calibration (still user-controlled)
        self.tm_enable_drift_cb.setChecked(True)

    def on_tm_error(self, err):
        """Thread error callback."""
        self.tm_run_btn.setEnabled(True)
        self.tm_exec_status.setText("Error!")
        self.tm_exec_status.setStyleSheet("color: #ff0000;")
        QMessageBox.critical(self, "Calibration Error", err)

    def update_kc_state(self):
        """Backward compatible no-op (older UI elements removed)."""
        # Backward compatible no-op (older UI elements removed)
        return

    def on_kc_enable_changed(self, state):
        """Handle k_c correction checkbox state change."""
        if state == 2 and hasattr(self, 'tm_calibrated_model') and self.tm_calibrated_model:
            # Checkbox checked and we have a calibrated model - set k_c
            kc_mean = float(self.tm_calibrated_model.get('kc_mean', 1.0))
            correction = kc_mean if abs(kc_mean) > 0.001 else 1.0
            self.tm_val_box.setValue(correction)

    def view_kc_plots(self):
        """Launch generated diagnostic Plotly HTML in system browser."""
        if self.tm_html_path and os.path.exists(self.tm_html_path):
            import webbrowser
            webbrowser.open(f"file://{os.path.abspath(self.tm_html_path)}")
        else:
            QMessageBox.warning(self, "Error", "Plot file not found.")

    def export_kc_model(self):
        """Dump calibrated factors to JSON for future use."""
        if not hasattr(self, 'tm_models') or not self.tm_models:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Calibrated Model", self.get_repo_path("configs") + "/kc_model.json", "JSON Files (*.json)")
        if not file_path:
            return
        try:
            import json
            m = self.tm_models['calibrated']
            export_data = {
                "version": "2.1",
                "calibrated": {
                    "kc_mean": float(m.get('kc_mean', 1.0)),
                    "drift_kg_per_h": float(m.get('drift_kg_per_h', 0.0)),
                    "eps_inlet_kg_per_s": float(m.get('eps_inlet_kg_per_s', 0.0)),
                    "r2": float(m.get('r2', 0.0)),
                    "rmse": float(m.get('rmse', 0.0)),
                }
            }
            with open(file_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            QMessageBox.information(self, "Export", "Model exported successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def import_kc_model(self):
        """Load previously calibrated k_c factors from JSON."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Import Calibrated Model", self.get_repo_path("configs"), "JSON Files (*.json)")
        if not file_path:
            return
        try:
            import json
            with open(file_path, 'r') as f:
                data = json.load(f)

            if 'calibrated' not in data:
                raise ValueError("Invalid model file: missing 'calibrated'")

            m = data['calibrated']
            self.tm_models = {
                'calibrated': {
                    'kc_mean': float(m.get('kc_mean', 1.0)),
                    'drift_kg_per_h': float(m.get('drift_kg_per_h', 0.0)),
                    'eps_inlet_kg_per_s': float(m.get('eps_inlet_kg_per_s', 0.0)),
                    'r2': float(m.get('r2', 0.0)),
                    'rmse': float(m.get('rmse', 0.0)),
                }
            }
            self.tm_calibrated_model = self.tm_models['calibrated']

            mm = self.tm_models['calibrated']
            kc_coeff_import = mm['kc_mean'] if abs(mm['kc_mean']) > 0.001 else 1.0
            self.tm_res_cal.setText(
                f"k_c = {kc_coeff_import:.4f} | R² = {mm['r2']:.4f} | RMSE = {mm['rmse']/1000:.1f}t (Imported)"
            )
            self.tm_res_drift.setText(
                f"b = {mm['drift_kg_per_h']:.2f} kg/h | eps_inlet = {mm['eps_inlet_kg_per_s']:.4f} kg/s (Imported)"
            )
            self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")

            self.tm_export_btn.setEnabled(True)
            # Set capacitance coefficient (k_c) - user can override
            kc_mean_import = float(mm['kc_mean'])
            correction_import = kc_mean_import if abs(kc_mean_import) > 0.001 else 1.0
            self.tm_val_box.setValue(correction_import)
            QMessageBox.information(self, "Import", "Model imported successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", str(e))

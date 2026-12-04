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
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        
        info = QLabel("💡 Upload transient DCS data to calibrate k_c (OLS & engine reciprocal) and inlet meter drift against theoretical linepack.")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Data Input Group
        data_group = QGroupBox("DCS Data Input")
        data_layout = QVBoxLayout()
        data_layout.setSpacing(6)
        
        # Preview Table
        self.tm_table = QTableWidget(0, 7)
        self.tm_table.setHorizontalHeaderLabels([
            "Date", "Inlet Q\n(kg/s)", "Inlet P\n(barg)", "Inlet T\n(°C)", 
            "Outlet Q\n(kg/s)", "Outlet P\n(barg)", "Outlet T\n(°C)"
        ])
        self.tm_table.verticalHeader().setVisible(False)
        self.tm_table.setMinimumHeight(125)
        self.tm_table.setMaximumHeight(155)
        self.tm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tm_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        data_layout.addWidget(self.tm_table)
        
        # Buttons and status below table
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
        
        status_layout = QHBoxLayout()
        status_layout.addWidget(self.tm_status_label)
        
        self.tm_data_summary = QLabel("")
        self.tm_data_summary.setStyleSheet("color: #00ff00; font-size: 9pt;")
        status_layout.addWidget(self.tm_data_summary)
        status_layout.addStretch()
        data_layout.addLayout(status_layout)

        # Automatic CSV Column Validator / Disambiguator banner (non-blocking)
        self.tm_validation_warnings = []
        self.tm_validation_banner = QLabel(
            "CSV Validator: Load a DCS archive to check pressure/temperature units and INLET Q drift compensation."
        )
        self.tm_validation_banner.setWordWrap(True)
        self.tm_validation_banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.tm_validation_banner.setStyleSheet(
            "background-color: #2b2b2b; color: #aaaaaa; border: 1px solid #444; "
            "border-radius: 4px; padding: 6px 8px; font-size: 9pt;"
        )
        data_layout.addWidget(self.tm_validation_banner)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Execution & Results
        exec_group = QGroupBox("Calibration Settings && Results")
        exec_layout = QVBoxLayout()
        exec_layout.setSpacing(6)
        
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
        
        self.tm_run_btn = QPushButton("⚙️ Run Calibration")
        self.tm_run_btn.setStyleSheet("""
            QPushButton { background-color: #2d7a2d; font-weight: bold; font-size: 11pt; padding: 7px; }
            QPushButton:hover { background-color: #3a9a3a; }
            QPushButton:disabled { background-color: #2a4a2a; color: #888888; }
        """)
        self.tm_run_btn.clicked.connect(self.run_transient_matching)
        exec_layout.addWidget(self.tm_run_btn)
        
        self.tm_exec_status = QLabel("Ready")
        self.tm_exec_status.setStyleSheet("color: #dcdcdc; font-style: italic;")
        exec_layout.addWidget(self.tm_exec_status)
        
        # Dual k_c & Drift Results Grid
        res_grid = QGridLayout()
        res_grid.setSpacing(5)
        res_grid.addWidget(QLabel("OLS Regression (k_c^OLS):"), 0, 0)
        self.tm_res_cal = QLabel("—")
        self.tm_res_cal.setWordWrap(True)
        self.tm_res_cal.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        res_grid.addWidget(self.tm_res_cal, 0, 1)

        res_grid.addWidget(QLabel("Engine Multiplier (k_c^engine):"), 1, 0)
        self.tm_res_kc_engine = QLabel("— (written to simulation_config.json as kc_multiplier)")
        self.tm_res_kc_engine.setStyleSheet("color: #88ccff;")
        self.tm_res_kc_engine.setWordWrap(True)
        self.tm_res_kc_engine.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        res_grid.addWidget(self.tm_res_kc_engine, 1, 1)

        res_grid.addWidget(QLabel("Drift (for inlet correction):"), 2, 0)
        self.tm_res_drift = QLabel("—")
        self.tm_res_drift.setWordWrap(True)
        self.tm_res_drift.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        res_grid.addWidget(self.tm_res_drift, 2, 1)
        
        res_grid.setColumnStretch(1, 1)
        exec_layout.addLayout(res_grid)
        
        # Apply logic: 2 compact rows so nothing overflows horizontally
        apply_checks_layout = QHBoxLayout()
        apply_checks_layout.setSpacing(15)

        self.tm_enable_kc_cb = QCheckBox("Enable Capacitance Coefficient (k_c^engine)")
        self.tm_enable_kc_cb.setChecked(False)
        self.tm_enable_kc_cb.stateChanged.connect(self.on_kc_enable_changed)
        apply_checks_layout.addWidget(self.tm_enable_kc_cb)

        self.tm_enable_drift_cb = QCheckBox("Enable inlet drift correction in simulation")
        self.tm_enable_drift_cb.setChecked(False)
        apply_checks_layout.addWidget(self.tm_enable_drift_cb)
        apply_checks_layout.addStretch()
        exec_layout.addLayout(apply_checks_layout)

        apply_val_layout = QHBoxLayout()
        apply_val_layout.setSpacing(10)
        kc_box_label = QLabel("Active Engine Multiplier k_c^engine (→ simulation_config.json):")
        kc_box_label.setToolTip(
            "Reciprocal engine capacitance multiplier k_c^engine = 1 / k_c^OLS written to "
            "simulation_config.json as 'kc_multiplier' when enabled."
        )
        apply_val_layout.addWidget(kc_box_label)
        self.tm_val_box = QDoubleSpinBox()
        self.tm_val_box.setDecimals(4)
        self.tm_val_box.setRange(0.01, 10.0)
        self.tm_val_box.setValue(1.0)
        self.tm_val_box.setSingleStep(0.01)
        self.tm_val_box.setFixedWidth(110)
        self.tm_val_box.setEnabled(True)
        self.tm_val_box.setToolTip(kc_box_label.toolTip())
        apply_val_layout.addWidget(self.tm_val_box)
        apply_val_layout.addStretch()
        exec_layout.addLayout(apply_val_layout)
        
        # Plots & Import/Export: Evenly spaced taking full width
        tools_layout = QHBoxLayout()
        self.tm_view_plots_btn = QPushButton("🔍 View Diagnostic Plots")
        self.tm_view_plots_btn.clicked.connect(self.view_kc_plots)
        self.tm_view_plots_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_view_plots_btn, 1)
        
        self.tm_export_btn = QPushButton("💾 Export Calibrated Model")
        self.tm_export_btn.clicked.connect(self.export_kc_model)
        self.tm_export_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_export_btn, 1)
        
        self.tm_import_btn = QPushButton("📥 Import Calibrated Model")
        self.tm_import_btn.clicked.connect(self.import_kc_model)
        tools_layout.addWidget(self.tm_import_btn, 1)
        
        exec_layout.addLayout(tools_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        
        self.transient_df = None
        self.tm_html_path = None
        self.tm_models = None
        self.tm_calibrated_model = None
        
        return widget

    def extract_kc_values(self, model_dict):
        """Extract (k_c_ols, k_c_engine) consistently from new or legacy calibration dicts.

        Convention (Spec v4 Section 2.1.3):
            ΔM_th ≈ k_c^OLS * ΔM_DCS + b * t
            k_c^engine = 1 / k_c^OLS  (written to simulation_config.json as kc_multiplier)
        """
        if not model_dict:
            return 1.0, 1.0

        kc_ols = model_dict.get('kc_ols')
        if kc_ols is None:
            kc_ols = model_dict.get('k_c_ols')
        if kc_ols is None:
            kc_ols = model_dict.get('kc_mean', 1.0)
        kc_ols = float(kc_ols) if kc_ols is not None else 1.0
        if not np.isfinite(kc_ols) or abs(kc_ols) <= 1e-6:
            kc_ols = 1.0

        kc_engine = model_dict.get('kc_engine')
        if kc_engine is None:
            kc_engine = model_dict.get('k_c_engine')
        if kc_engine is None:
            kc_engine = 1.0 / kc_ols
        else:
            kc_engine = float(kc_engine)
            if not np.isfinite(kc_engine) or abs(kc_engine) <= 1e-6:
                kc_engine = 1.0 / kc_ols

        return float(kc_ols), float(kc_engine)

    def update_tm_result_labels(self, model_dict, imported=False):
        """Display both k_c^OLS and k_c^engine = 1/k_c^OLS plus drift metrics."""
        kc_ols, kc_engine = self.extract_kc_values(model_dict)
        r2 = float(model_dict.get('r2', 0.0))
        rmse_t = float(model_dict.get('rmse', 0.0)) / 1000.0
        drift_kg_h = float(model_dict.get('drift_kg_per_h', 0.0))
        eps_inlet = float(model_dict.get('eps_inlet_kg_per_s', 0.0))
        suffix = " (Imported)" if imported else ""

        self.tm_res_cal.setText(
            f"k_c^OLS = {kc_ols:.4f} | k_c^engine = {kc_engine:.4f} | "
            f"R² = {r2:.4f} | RMSE = {rmse_t:.1f} t{suffix}"
        )
        self.tm_res_cal.setStyleSheet("color: #00ff00; font-weight: bold;")

        if hasattr(self, 'tm_res_kc_engine'):
            self.tm_res_kc_engine.setText(
                f"k_c^engine = {kc_engine:.4f} (= 1 / {kc_ols:.4f})  "
                f"→ written to simulation_config.json as kc_multiplier{suffix}"
            )
            self.tm_res_kc_engine.setStyleSheet("color: #69f0ae; font-weight: bold;")

        self.tm_res_drift.setText(
            f"b = {drift_kg_h:.2f} kg/h | eps_inlet = {eps_inlet:.4f} kg/s{suffix}"
        )
        self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")
        return kc_ols, kc_engine

    def validate_transient_csv_df(self, df, raw_columns=None, file_path=None):
        """Run automatic non-blocking DCS CSV column & unit validation.

        Detects:
          1. Pressures in Pa or kPa instead of barg (or inverted inlet/outlet pressures).
          2. Temperatures in Kelvin instead of °C.
          3. INLET Q appearing pre-compensated for meter drift (from header/filename hints
             or near-zero physical mass-balance residual over >= 24 h).
          4. Non-finite values or non-monotonic DATE timestamps.
        """
        warnings_list = []
        raw_cols = list(raw_columns) if raw_columns is not None else list(df.columns)
        df_clean = df.copy()
        df_clean.columns = df_clean.columns.astype(str).str.strip()

        # 1. Non-finite checks
        num_cols = ["INLET Q", "INLET P", "INLET T", "OUTLET Q", "OUTLET P", "OUTLET T"]
        for col in num_cols:
            if col in df_clean.columns:
                vals = pd.to_numeric(df_clean[col], errors='coerce').to_numpy(dtype=float)
                n_bad = int(np.sum(~np.isfinite(vals)))
                if n_bad > 0:
                    warnings_list.append(
                        f"Column '{col}' contains {n_bad} non-finite (NaN/Inf) entries."
                    )

        # 2. Pressure unit disambiguator (Pa / kPa vs barg)
        p_in_fin = np.array([], dtype=float)
        p_out_fin = np.array([], dtype=float)
        pressures_in_barg = True
        if "INLET P" in df_clean.columns and "OUTLET P" in df_clean.columns:
            p_in = pd.to_numeric(df_clean["INLET P"], errors='coerce').to_numpy(dtype=float)
            p_out = pd.to_numeric(df_clean["OUTLET P"], errors='coerce').to_numpy(dtype=float)
            p_in_fin = p_in[np.isfinite(p_in)]
            p_out_fin = p_out[np.isfinite(p_out)]
        if len(p_in_fin) > 0 and len(p_out_fin) > 0:
            p_max = float(max(np.max(p_in_fin), np.max(p_out_fin)))
            p_med_in = float(np.median(p_in_fin))
            p_med_out = float(np.median(p_out_fin))
            if p_max > 10_000.0:
                pressures_in_barg = False
                warnings_list.append(
                    f"Pressure units appear to be Pa (median INLET P = {p_med_in:.0f}, "
                    f"OUTLET P = {p_med_out:.0f}) instead of barg. Calibration expects gauge pressure in barg."
                )
            elif p_max > 500.0:
                pressures_in_barg = False
                warnings_list.append(
                    f"Pressure units appear to be kPa (max = {p_max:.1f}) instead of barg."
                )
            elif p_med_in < p_med_out - 0.5:
                warnings_list.append(
                    f"Median INLET P ({p_med_in:.2f} barg) < OUTLET P ({p_med_out:.2f} barg); "
                    f"verify INLET P / OUTLET P column assignments."
                )

        # 3. Temperature unit disambiguator (K vs °C)
        if "INLET T" in df_clean.columns and "OUTLET T" in df_clean.columns:
            t_in = pd.to_numeric(df_clean["INLET T"], errors='coerce').to_numpy(dtype=float)
            t_out = pd.to_numeric(df_clean["OUTLET T"], errors='coerce').to_numpy(dtype=float)
            t_fin = np.concatenate([t_in[np.isfinite(t_in)], t_out[np.isfinite(t_out)]])
            if len(t_fin) > 0 and float(np.max(t_fin)) > 180.0:
                warnings_list.append(
                    f"Temperatures appear to be in Kelvin (max = {float(np.max(t_fin)):.1f}) "
                    f"rather than °C. Calibration expects °C."
                )

        # 4. Pre-compensated INLET Q drift detector
        drift_hint_tokens = ("comp", "corr", "drift", "adjust", "debiased", "net_inlet")
        fname = os.path.basename(str(file_path or "")).lower()
        header_hint = any(
            any(tok in str(c).lower() for tok in drift_hint_tokens)
            for c in raw_cols
        )
        file_hint = any(tok in fname for tok in ("comp", "drift_corr", "debiased", "compensated"))

        est_drift_kg_s = None
        if header_hint or file_hint:
            warnings_list.append(
                "INLET Q may already be pre-compensated for drift (detected from column/file naming). "
                "Verify before enabling additional inlet drift correction."
            )
        elif (
            len(df_clean) >= 24
            and pressures_in_barg
            and len(p_in_fin) >= 2
            and len(p_out_fin) >= 2
            and "INLET Q" in df_clean.columns
            and "OUTLET Q" in df_clean.columns
        ):
            q_in = pd.to_numeric(df_clean["INLET Q"], errors='coerce').to_numpy(dtype=float)
            q_out = pd.to_numeric(df_clean["OUTLET Q"], errors='coerce').to_numpy(dtype=float)
            valid_q = np.isfinite(q_in) & np.isfinite(q_out)
            if np.sum(valid_q) >= 24:
                mean_dq = float(np.mean(q_in[valid_q] - q_out[valid_q]))
                # Elapsed span in hours
                try:
                    dt_span_hr = (
                        pd.to_datetime(df_clean["DATE"].iloc[-1]) - pd.to_datetime(df_clean["DATE"].iloc[0])
                    ).total_seconds() / 3600.0
                except Exception:
                    dt_span_hr = float(len(df_clean) - 1)
                if dt_span_hr <= 0:
                    dt_span_hr = float(max(len(df_clean) - 1, 1))

                # Approximate geometric linepack sensitivity dM/dP [kg/bar]
                diameter = (
                    float(self.diameter_input['spinbox'].value())
                    if hasattr(self, 'diameter_input')
                    else 1.2192
                )
                length = 450085.0
                if hasattr(self, 'elevation_table') and self.elevation_table.rowCount() >= 2:
                    try:
                        length = float(self.elevation_table.item(self.elevation_table.rowCount() - 1, 0).text())
                    except Exception:
                        pass
                pipe_vol = (np.pi / 4.0) * (diameter ** 2) * length
                # For natural gas (~96% CH4, Z~0.88, R_s~500 J/kg-K, T~305 K): d(rho)/dP ~ 0.78 kg/(m^3*bar)
                dm_dp_kg_per_bar = pipe_vol * 0.78
                dp_avg_bar = 0.5 * ((p_in_fin[-1] - p_in_fin[0]) + (p_out_fin[-1] - p_out_fin[0]))
                expected_mean_dq = (dp_avg_bar * dm_dp_kg_per_bar) / (dt_span_hr * 3600.0)
                est_drift_kg_s = mean_dq - expected_mean_dq

                if abs(est_drift_kg_s) < 0.30:
                    warnings_list.append(
                        f"INLET Q appears pre-compensated for meter drift (estimated residual drift "
                        f"{est_drift_kg_s:+.2f} kg/s over {dt_span_hr:.0f} h). Avoid double-applying "
                        f"inlet drift correction if flows are already drift-adjusted."
                    )

        # 5. Monotonic timestamp check
        if "DATE" in df_clean.columns and len(df_clean) >= 2:
            try:
                dt_series = pd.to_datetime(df_clean["DATE"])
                if not dt_series.is_monotonic_increasing:
                    warnings_list.append("DATE column is not strictly monotonic increasing.")
            except Exception:
                pass

        self.tm_validation_warnings = warnings_list
        if hasattr(self, 'tm_validation_banner'):
            if warnings_list:
                banner_text = "⚠️ CSV Validator Warning(s):\n• " + "\n• ".join(warnings_list)
                self.tm_validation_banner.setText(banner_text)
                self.tm_validation_banner.setStyleSheet(
                    "background-color: #3d2e00; color: #ffd166; border: 1px solid #ffaa00; "
                    "border-radius: 4px; padding: 6px 8px; font-size: 9pt; font-weight: bold;"
                )
            else:
                drift_note = (
                    f" | raw uncompensated INLET Q detected (est. drift {est_drift_kg_s:+.2f} kg/s)"
                    if est_drift_kg_s is not None
                    else ""
                )
                self.tm_validation_banner.setText(
                    f"✔ CSV Validator OK: Pressure (barg) and Temperature (°C) ranges valid{drift_note}."
                )
                self.tm_validation_banner.setStyleSheet(
                    "background-color: #14331c; color: #69f0ae; border: 1px solid #2d7a2d; "
                    "border-radius: 4px; padding: 6px 8px; font-size: 9pt;"
                )

        if warnings_list and hasattr(self, 'output_text'):
            for w in warnings_list:
                self.output_text.append(f"⚠️ DCS CSV Validator: {w}")

        return warnings_list

    def load_transient_csv(self):
        """Prompt user for empirical transient dataset."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Load DCS CSV", self.get_repo_path("data"), "CSV Files (*.csv)")
        if not file_path: return
        self.load_transient_csv_direct(file_path)

    def load_transient_csv_direct(self, file_path, df=None):
        """Parse and validate transient DCS data, asserting required columns."""
        import pandas as pd
        try:
            raw_columns = None
            if df is None:
                df = pd.read_csv(file_path, parse_dates=['DATE'])
                raw_columns = list(df.columns)
                df.columns = df.columns.str.strip()
            else:
                raw_columns = list(df.columns)
                df = df.copy()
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
            for i, (_, row) in enumerate(preview.iterrows()):
                self.tm_table.setItem(i, 0, QTableWidgetItem(str(row["DATE"])))
                self.tm_table.setItem(i, 1, QTableWidgetItem(f"{row['INLET Q']:.2f}"))
                self.tm_table.setItem(i, 2, QTableWidgetItem(f"{row['INLET P']:.2f}"))
                self.tm_table.setItem(i, 3, QTableWidgetItem(f"{row['INLET T']:.2f}"))
                self.tm_table.setItem(i, 4, QTableWidgetItem(f"{row['OUTLET Q']:.2f}"))
                self.tm_table.setItem(i, 5, QTableWidgetItem(f"{row['OUTLET P']:.2f}"))
                self.tm_table.setItem(i, 6, QTableWidgetItem(f"{row['OUTLET T']:.2f}"))

            # Run automatic non-blocking CSV Column Validator / Disambiguator
            self.validate_transient_csv_df(df, raw_columns=raw_columns, file_path=file_path)
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load CSV: {e}")

    def clear_transient_data(self):
        """Reset transient data state."""
        self.transient_df = None
        self.tm_file_path = None
        self.tm_table.setRowCount(0)
        self.tm_status_label.setText("Status: No data loaded")
        self.tm_status_label.setStyleSheet("color: #aaa;")
        self.tm_data_summary.setText("")
        self.tm_validation_warnings = []
        if hasattr(self, 'tm_validation_banner'):
            self.tm_validation_banner.setText(
                "CSV Validator: Load a DCS archive to check pressure/temperature units and INLET Q drift compensation."
            )
            self.tm_validation_banner.setStyleSheet(
                "background-color: #2b2b2b; color: #aaaaaa; border: 1px solid #444; "
                "border-radius: 4px; padding: 6px 8px; font-size: 9pt;"
            )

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

        _, kc_engine = self.update_tm_result_labels(m, imported=False)

        # Update active capacitance multiplier box with k_c^engine = 1 / k_c^OLS
        self.tm_val_box.setValue(kc_engine)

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
        return

    def on_kc_enable_changed(self, state):
        """Handle k_c correction checkbox state change."""
        if state == 2 and hasattr(self, 'tm_calibrated_model') and self.tm_calibrated_model:
            _, kc_engine = self.extract_kc_values(self.tm_calibrated_model)
            self.tm_val_box.setValue(kc_engine)

    def view_kc_plots(self):
        """Launch generated diagnostic Plotly HTML in system browser."""
        if self.tm_html_path and os.path.exists(self.tm_html_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.tm_html_path)))
        else:
            QMessageBox.warning(self, "Error", "Plot file not found.")

    def export_kc_model(self):
        """Dump calibrated factors (both k_c^OLS and k_c^engine) to JSON for future use."""
        if not hasattr(self, 'tm_models') or not self.tm_models:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Calibrated Model", self.get_repo_path("configs") + "/kc_model.json", "JSON Files (*.json)")
        if not file_path:
            return
        try:
            import json
            m = self.tm_models['calibrated']
            kc_ols, kc_engine = self.extract_kc_values(m)
            export_data = {
                "version": "2.2",
                "calibrated": {
                    "k_c_ols": float(kc_ols),
                    "k_c_engine": float(kc_engine),
                    "kc_ols": float(kc_ols),
                    "kc_engine": float(kc_engine),
                    "kc_mean": float(kc_ols),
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
            kc_ols, kc_engine = self.extract_kc_values(m)
            self.tm_models = {
                'calibrated': {
                    'kc_ols': kc_ols,
                    'kc_engine': kc_engine,
                    'kc_mean': kc_ols,
                    'drift_kg_per_h': float(m.get('drift_kg_per_h', 0.0)),
                    'eps_inlet_kg_per_s': float(m.get('eps_inlet_kg_per_s', 0.0)),
                    'r2': float(m.get('r2', 0.0)),
                    'rmse': float(m.get('rmse', 0.0)),
                }
            }
            self.tm_calibrated_model = self.tm_models['calibrated']

            _, kc_engine_import = self.update_tm_result_labels(self.tm_calibrated_model, imported=True)
            self.tm_export_btn.setEnabled(True)
            self.tm_val_box.setValue(kc_engine_import)
            QMessageBox.information(self, "Import", "Model imported successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", str(e))

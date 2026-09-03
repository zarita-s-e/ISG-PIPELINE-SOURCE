from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import os
import pandas as pd
import numpy as np

class ExportTabMixin:
    def create_export_tab(self):
        """Create CSV export tab with modular data selection."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        # Info label
        info_label = QLabel("Export simulation data to CSV files")
        info_label.setStyleSheet("color: #ffffff; font-size: 11pt; font-weight: bold;")
        layout.addWidget(info_label)
        
        # Data selection group
        data_group = QGroupBox("Select Data to Export")
        data_layout = QVBoxLayout()
        
        # Create checkboxes for each data type
        self.export_checkboxes = {}
        
        export_types = [
            ("times", "Time Series", "Time points (seconds and datetime)"),
            ("pressures", "Pressure Data", "Pressure at all nodes over time (barg)"),
            ("mass_flows", "Mass Flow Data", "Mass flow rates between nodes over time (kg/h)"),
            ("line_pack", "Line Pack Data", "Total gas inventory over time (kg)"),
            ("temperatures", "Temperature Data", "Temperature boundary conditions (°C)"),
            ("conservation", "Mass Conservation", "Mass conservation analysis metrics"),
            ("config", "Configuration", "Complete simulation configuration parameters"),
            ("trip_events", "HRM Trip Events", "HRM trip detection events and timing"),
            ("summary", "Simulation Summary", "Key simulation results and performance metrics")
        ]
        
        for key, name, tooltip in export_types:
            checkbox = QCheckBox(name)
            checkbox.setToolTip(tooltip)
            checkbox.setStyleSheet("font-size: 10pt;")
            # Default selections - most commonly used data
            if key in ["times", "pressures", "mass_flows", "summary"]:
                checkbox.setChecked(True)
            self.export_checkboxes[key] = checkbox
            data_layout.addWidget(checkbox)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Selection buttons
        select_layout = QHBoxLayout()
        select_layout.setSpacing(15)
        
        select_all_export_btn = QPushButton("  ✔  Select All")
        select_all_export_btn.clicked.connect(self.select_all_exports)
        select_all_export_btn.setToolTip("Select all data types for export")
        
        deselect_all_export_btn = QPushButton("✗ Deselect All")
        deselect_all_export_btn.clicked.connect(self.deselect_all_exports)
        deselect_all_export_btn.setToolTip("Deselect all data types")
        
        select_layout.addWidget(select_all_export_btn)
        select_layout.addWidget(deselect_all_export_btn)
        select_layout.addStretch()
        
        layout.addSpacing(10)
        layout.addLayout(select_layout)
        layout.addSpacing(10)
        
        # Export options group
        export_group = QGroupBox("Export Options")
        export_layout = QVBoxLayout()
        
        # File format selection
        format_layout = QHBoxLayout()
        format_label = QLabel("File Format:")
        format_label.setMinimumWidth(120)
        format_label.setStyleSheet("color: #ffffff;")
        
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(["CSV (Comma Separated)", "TSV (Tab Separated)", "Excel (.xlsx)"])
        self.export_format_combo.setCurrentIndex(0)
        self.export_format_combo.setFixedWidth(200)
        
        format_layout.addWidget(format_label)
        format_layout.addWidget(self.export_format_combo)
        format_layout.addStretch()
        export_layout.addLayout(format_layout)
        
        # Include headers option
        self.include_headers_check = QCheckBox("Include column headers")
        self.include_headers_check.setChecked(True)
        self.include_headers_check.setToolTip("Include descriptive headers in exported files")
        export_layout.addWidget(self.include_headers_check)
        
        # Include timestamps option
        self.include_timestamps_check = QCheckBox("Include datetime timestamps")
        self.include_timestamps_check.setChecked(True)
        self.include_timestamps_check.setToolTip("Convert time to datetime format using simulation start time")
        export_layout.addWidget(self.include_timestamps_check)
        
        # Unit conversion options
        self.convert_units_check = QCheckBox("Convert to engineering units")
        self.convert_units_check.setChecked(True)
        self.convert_units_check.setToolTip("Convert pressures to barg, mass flows to kg/h, temperatures to °C")
        export_layout.addWidget(self.convert_units_check)
        
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)
        
        # Export buttons
        button_layout = QVBoxLayout()
        button_layout.setSpacing(15)
        
        self.export_selected_btn = QPushButton("📁 Export Selected Data")
        self.export_selected_btn.clicked.connect(self.export_selected_data)
        self.export_selected_btn.setEnabled(False)
        self.export_selected_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7a2d;
                font-weight: bold;
                font-size: 12px;
                min-height: 35px;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
            }
        """)
        self.export_selected_btn.setToolTip("Export selected data types to CSV files")
        button_layout.addWidget(self.export_selected_btn)
        
        export_info = QLabel("⚠️ Note: Run simulation first to enable data export")
        export_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        button_layout.addWidget(export_info)
        
        layout.addLayout(button_layout)
        layout.addStretch()
        
        return widget

    def select_all_exports(self):
        """Select all export checkboxes."""
        for checkbox in self.export_checkboxes.values():
            checkbox.setChecked(True)
    
    def deselect_all_exports(self):
        """Deselect all export checkboxes."""
        for checkbox in self.export_checkboxes.values():
            checkbox.setChecked(False)

    def export_selected_data(self):
        """Export selected simulation data to CSV files."""
        if self.results is None:
            QMessageBox.warning(self, "No Data", "Please run a simulation first to generate data for export.")
            return
        
        # Get selected data types
        selected_types = []
        for key, checkbox in self.export_checkboxes.items():
            if checkbox.isChecked():
                selected_types.append(key)
        
        if not selected_types:
            QMessageBox.warning(self, "No Selection", "Please select at least one data type to export.")
            return
        
        # Choose export directory (default to data/ folder)
        export_dir = QFileDialog.getExistingDirectory(
            self, "Select Export Directory", 
            self.get_repo_path("data"), 
            QFileDialog.Option.ShowDirsOnly
        )
        
        if not export_dir:
            return
        
        try:
            # Get export options
            format_index = self.export_format_combo.currentIndex()
            include_headers = self.include_headers_check.isChecked()
            include_timestamps = self.include_timestamps_check.isChecked()
            convert_units = self.convert_units_check.isChecked()
            
            # Determine file extension
            if format_index == 0:  # CSV
                file_ext = ".csv"
                separator = ","
            elif format_index == 1:  # TSV
                file_ext = ".tsv"
                separator = "\t"
            else:  # Excel
                file_ext = ".xlsx"
                separator = ","
            
            exported_files = []
            
            # Get simulation start datetime for timestamp conversion
            start_dt = None
            if include_timestamps and 'simulation_start_datetime' in self.results:
                start_dt = self.results['simulation_start_datetime']
            
            # Export each selected data type
            for data_type in selected_types:
                try:
                    filename = f"simulation_{data_type}{file_ext}"
                    filepath = os.path.join(export_dir, filename)
                    
                    if data_type == "times":
                        self._export_times_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "pressures":
                        self._export_pressures_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "mass_flows":
                        self._export_mass_flows_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "line_pack":
                        self._export_line_pack_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "temperatures":
                        self._export_temperatures_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "densities":
                        self._export_densities_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "viscosities":
                        self._export_viscosities_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "conservation":
                        self._export_conservation_data(filepath, separator, include_headers)
                    elif data_type == "config":
                        self._export_config_data(filepath, separator, include_headers)
                    elif data_type == "trip_events":
                        self._export_trip_events_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "summary":
                        self._export_summary_data(filepath, separator, include_headers, convert_units)
                    
                    exported_files.append(filename)
                    
                except Exception as e:
                    error_msg = f"Error exporting {data_type}: {str(e)}"
                    self.output_text.append(f"❌ {error_msg}")
                    continue
            
            # Show success message
            if exported_files:
                success_msg = f"Successfully exported {len(exported_files)} files to:\n{export_dir}\n\nFiles:\n" + "\n".join(f"• {f}" for f in exported_files)
                QMessageBox.information(self, "Export Complete", success_msg)
                self.output_text.append(f"\n✅ Exported {len(exported_files)} data files to: {export_dir}")
            else:
                QMessageBox.warning(self, "Export Failed", "No files were successfully exported.")
                
        except Exception as e:
            error_msg = f"Export error: {str(e)}"
            self.output_text.append(f"\n❌ {error_msg}")
            QMessageBox.critical(self, "Export Error", error_msg)

    def _export_times_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export time series data."""
        times = self.results['times']
        
        # Create DataFrame
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_pressures_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export pressure data."""
        times = self.results['times']
        pressures = self.results['pressures']
        
        # Debug: Check array shapes
        print(f"Pressure array shape: {pressures.shape}")
        print(f"Times array shape: {times.shape}")
        
        # Handle different array orientations
        if pressures.shape[0] == len(times):
            # Shape is (n_times, n_nodes)
            n_nodes = pressures.shape[1]
            pressure_data = pressures
        else:
            # Shape is (n_nodes, n_times) - transpose it
            pressure_data = pressures.T
            n_nodes = pressures.shape[0]
        
        # Create DataFrame with proper structure
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Add pressure columns
        if convert_units:
            # Convert Pa to barg
            P_atm_pa = 101325.0
            for i in range(n_nodes):
                pressure_barg = (pressure_data[:, i] - P_atm_pa) / 1e5
                data[f'Pressure_Node_{i+1}_barg'] = pressure_barg
        else:
            # Keep in Pa
            for i in range(n_nodes):
                data[f'Pressure_Node_{i+1}_Pa'] = pressure_data[:, i]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_mass_flows_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export mass flow data."""
        times = self.results['times']
        mass_flows = self.results['mass_flows']
        
        # Debug: Check array shapes
        print(f"Mass flow array shape: {mass_flows.shape}")
        print(f"Times array shape: {times.shape}")
        
        # Handle different array orientations
        if mass_flows.shape[0] == len(times):
            # Shape is (n_times, n_segments)
            n_segments = mass_flows.shape[1]
            mass_flow_data = mass_flows
        else:
            # Shape is (n_segments, n_times) - transpose it
            mass_flow_data = mass_flows.T
            n_segments = mass_flows.shape[0]
        
        # Create DataFrame with proper structure
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Add mass flow columns
        if convert_units:
            # Convert kg/s to kg/h
            for i in range(n_segments):
                mass_flow_kg_h = mass_flow_data[:, i] * 3600
                data[f'MassFlow_Segment_{i+1}_kg_per_h'] = mass_flow_kg_h
        else:
            # Keep in kg/s
            for i in range(n_segments):
                data[f'MassFlow_Segment_{i+1}_kg_per_s'] = mass_flow_data[:, i]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_line_pack_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export line pack data."""
        times = self.results['times']
        line_pack = self.results['line_pack']
        
        # Create DataFrame
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['LinePack_kg'] = line_pack
        data['LinePack_tonnes'] = line_pack / 1000.0
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_temperatures_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export temperature data (computed from results)."""
        # Note: Temperature data would need to be computed from the simulation
        # For now, create a placeholder implementation
        times = self.results['times']
        
        # Create basic temperature data (this would need to be enhanced)
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Get boundary temperatures from config
        config = self.results.get('config', {})
        operating = config.get('operating')
        if operating:
            if convert_units:
                # Convert K to °C
                T_inlet_C = operating.T_inlet - 273.15
                T_outlet_C = operating.T_outlet - 273.15
                data['Inlet_Temp_C'] = [T_inlet_C] * len(times)
                data['Outlet_Temp_C'] = [T_outlet_C] * len(times)
            else:
                # Keep in K
                data['Inlet_Temp_K'] = [operating.T_inlet] * len(times)
                data['Outlet_Temp_K'] = [operating.T_outlet] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_densities_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export density data (computed from results)."""
        # Placeholder implementation - would need to compute densities from pressure/temperature
        times = self.results['times']
        
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['Note'] = ['Density calculation not yet implemented'] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_viscosities_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export viscosity data (computed from results)."""
        # Placeholder implementation - would need to compute viscosities from pressure/temperature
        times = self.results['times']
        
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['Note'] = ['Viscosity calculation not yet implemented'] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_conservation_data(self, filepath, separator, include_headers):
        """Export mass conservation analysis data."""
        conservation = self.results.get('conservation', {})
        
        data = {
            'Metric': ['Mean Absolute Error', 'Max Absolute Error', 'RMS Error', 'Normalized Mean Abs Error'],
            'Value': [
                conservation.get('mean_abs_error', 0),
                conservation.get('max_abs_error', 0),
                conservation.get('rms_error', 0),
                conservation.get('norm_mean_abs_error', 0)
            ],
            'Unit': ['kg/s', 'kg/s', 'kg/s', '%']
        }
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_config_data(self, filepath, separator, include_headers):
        """Export simulation configuration data."""
        try:
            config_dict = self.get_config_dict_for_export()
            
            # Flatten configuration for CSV export
            data = []
            for key, value in config_dict.items():
                if isinstance(value, (int, float, str, bool)):
                    data.append({'Parameter': key, 'Value': str(value)})
                elif isinstance(value, (list, tuple, np.ndarray)):
                    data.append({'Parameter': key, 'Value': str(list(value))})
                else:
                    data.append({'Parameter': key, 'Value': str(value)})
            
            df = pd.DataFrame(data)
            
            if filepath.endswith('.xlsx'):
                df.to_excel(filepath, index=False, header=include_headers)
            else:
                df.to_csv(filepath, sep=separator, index=False, header=include_headers)
                
        except Exception as e:
            # Fallback: export basic config info
            config = self.results.get('config', {})
            data = {'Parameter': ['Configuration Export Error'], 'Value': [str(e)]}
            df = pd.DataFrame(data)
            
            if filepath.endswith('.xlsx'):
                df.to_excel(filepath, index=False, header=include_headers)
            else:
                df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_trip_events_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export HRM trip events data."""
        # This will be populated when we implement trip detection
        times = self.results['times']
        
        data = {'Time_seconds': [], 'Event_Type': [], 'Description': []}
        
        if include_timestamps and start_dt:
            data['DateTime'] = []
        
        # Placeholder: Check if trip events exist in results
        trip_events = self.results.get('trip_events', [])
        
        if not trip_events:
            # No trip events detected
            data['Time_seconds'] = [0]
            data['Event_Type'] = ['No Trip Events']
            data['Description'] = ['No HRM trip events detected during simulation']
            if include_timestamps and start_dt:
                data['DateTime'] = [start_dt.strftime('%Y-%m-%d %H:%M:%S')]
        else:
            # Export actual trip events
            for event in trip_events:
                data['Time_seconds'].append(event.get('time', 0))
                data['Event_Type'].append(event.get('type', 'Trip'))
                data['Description'].append(event.get('description', 'HRM Trip Event'))
                if include_timestamps and start_dt:
                    event_dt = start_dt + timedelta(seconds=float(event.get('time', 0)))
                    data['DateTime'].append(event_dt.strftime('%Y-%m-%d %H:%M:%S'))
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_summary_data(self, filepath, separator, include_headers, convert_units=True):
        """Export simulation summary data."""
        import numpy as np
        
        # Collect key simulation metrics
        times = self.results['times']
        pressures = self.results['pressures']
        mass_flows = self.results['mass_flows']
        line_pack = self.results['line_pack']
        conservation = self.results.get('conservation', {})
        config = self.results.get('config', {})
        trip_events = self.results.get('trip_events', [])
        
        # Handle array orientation for pressures and mass flows
        if pressures.shape[0] == len(times):
            outlet_pressures = pressures[:, -1]  # Last node
            inlet_mass_flows = mass_flows[:, 0]   # First segment
        else:
            outlet_pressures = pressures[-1, :]  # Last node
            inlet_mass_flows = mass_flows[0, :]   # First segment
        
        # Calculate summary metrics
        simulation_duration_h = times[-1] / 3600
        
        if convert_units:
            # Convert to engineering units
            P_atm_pa = 101325.0
            outlet_p_min_barg = (np.min(outlet_pressures) - P_atm_pa) / 1e5
            outlet_p_max_barg = (np.max(outlet_pressures) - P_atm_pa) / 1e5
            outlet_p_avg_barg = (np.mean(outlet_pressures) - P_atm_pa) / 1e5
            mass_flow_min_kg_h = np.min(inlet_mass_flows) * 3600
            mass_flow_max_kg_h = np.max(inlet_mass_flows) * 3600
            mass_flow_avg_kg_h = np.mean(inlet_mass_flows) * 3600
            pressure_units = "barg"
            flow_units = "kg/h"
        else:
            # Keep SI units
            outlet_p_min_barg = np.min(outlet_pressures)
            outlet_p_max_barg = np.max(outlet_pressures)
            outlet_p_avg_barg = np.mean(outlet_pressures)
            mass_flow_min_kg_h = np.min(inlet_mass_flows)
            mass_flow_max_kg_h = np.max(inlet_mass_flows)
            mass_flow_avg_kg_h = np.mean(inlet_mass_flows)
            pressure_units = "Pa"
            flow_units = "kg/s"
        
        # Create summary data
        summary_data = []
        
        # Simulation info
        summary_data.extend([
            ["Simulation Duration", f"{simulation_duration_h:.2f}", "hours"],
            ["Time Steps", str(len(times)), "steps"],
            ["Spatial Nodes", str(pressures.shape[-1] if pressures.shape[0] == len(times) else pressures.shape[0]), "nodes"],
            
            # Outlet pressure statistics
            [f"Min Outlet Pressure", f"{outlet_p_min_barg:.3f}", pressure_units],
            [f"Max Outlet Pressure", f"{outlet_p_max_barg:.3f}", pressure_units],
            [f"Avg Outlet Pressure", f"{outlet_p_avg_barg:.3f}", pressure_units],
            
            # Mass flow statistics
            [f"Min Mass Flow", f"{mass_flow_min_kg_h:.2f}", flow_units],
            [f"Max Mass Flow", f"{mass_flow_max_kg_h:.2f}", flow_units],
            [f"Avg Mass Flow", f"{mass_flow_avg_kg_h:.2f}", flow_units],
            
            # Line pack statistics
            ["Min Line Pack", f"{np.min(line_pack):.1f}", "kg"],
            ["Max Line Pack", f"{np.max(line_pack):.1f}", "kg"],
            ["Avg Line Pack", f"{np.mean(line_pack):.1f}", "kg"],
            ["Line Pack Change", f"{line_pack[-1] - line_pack[0]:.1f}", "kg"],
        ])
        
        # Conservation metrics
        if conservation:
            summary_data.extend([
                ["Mass Conservation Error (Mean)", f"{conservation.get('mean_abs_error', 0):.2e}", "kg/s"],
                ["Mass Conservation Error (Max)", f"{conservation.get('max_abs_error', 0):.2e}", "kg/s"],
                ["Mass Conservation Error (RMS)", f"{conservation.get('rms_error', 0):.2e}", "kg/s"],
            ])
        
        # Trip events
        if trip_events:
            trip_time_h = trip_events[0]['time'] / 3600
            summary_data.append(["HRM Trip Time", f"{trip_time_h:.3f}", "hours"])
            trip_pressure = trip_events[0].get('pressure_barg', 'N/A')
            if isinstance(trip_pressure, (int, float)):
                summary_data.append(["HRM Trip Pressure", f"{trip_pressure:.2f}", "barg"])
        else:
            summary_data.append(["HRM Trip Events", "None Detected", "-"])
        
        # Configuration summary
        operating = config.get('operating')
        if operating:
            if convert_units:
                inlet_p_barg = (operating.p_inlet - 101325) / 1e5
                outlet_p_barg = (operating.p_outlet - 101325) / 1e5
                inlet_t_c = operating.T_inlet - 273.15
                outlet_t_c = operating.T_outlet - 273.15
                mass_flow_kg_h = operating.mass_flow * 3600
                summary_data.extend([
                    ["Config: Inlet Pressure", f"{inlet_p_barg:.2f}", "barg"],
                    ["Config: Outlet Pressure", f"{outlet_p_barg:.2f}", "barg"],
                    ["Config: Inlet Temperature", f"{inlet_t_c:.1f}", "°C"],
                    ["Config: Outlet Temperature", f"{outlet_t_c:.1f}", "°C"],
                    ["Config: Mass Flow", f"{mass_flow_kg_h:.1f}", "kg/h"],
                ])
        
        # Pipeline info
        pipeline = config.get('pipeline')
        if pipeline:
            summary_data.extend([
                ["Pipeline Length", f"{pipeline.length/1000:.2f}", "km"],
                ["Pipeline Diameter", f"{pipeline.diameter*1000:.1f}", "mm"],
                ["Pipeline Roughness", f"{pipeline.roughness*1000:.3f}", "mm"],
            ])
        
        # Create DataFrame
        df = pd.DataFrame(summary_data, columns=['Parameter', 'Value', 'Units'])
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)


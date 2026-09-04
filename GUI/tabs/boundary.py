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
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.optimize import minimize_scalar
import engine as ISG
from engine.utils import normalize_composition, NumpyEncoder

class BoundaryTabMixin:
    """
    A GUI mixin class providing layout and event logic for the boundary conditions tab.
    Allows the user to orchestrate time-dependent disturbances (e.g., compressor trips).
    """
    
    def create_boundary_tab(self):
        """Create boundary conditions tab with dynamic table management."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)  # Add margins
        layout.setSpacing(15)  # Add spacing between groups
        
        # Mode selection
        mode_group = QGroupBox("Boundary Condition Mode")
        mode_layout = QVBoxLayout()
        
        self.bc_mode_combo = QComboBox()
        self.bc_mode_combo.addItems(["Auto (Default)", "Multiplier Schedule", "Absolute Schedule"])
        self.bc_mode_combo.currentIndexChanged.connect(self.on_bc_mode_changed)
        mode_layout.addWidget(self.bc_mode_combo)
        
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)
        
        # Inlet boundary group
        self.inlet_group = QGroupBox("Inlet Boundary Conditions")
        inlet_layout = QVBoxLayout()
        
        # Inlet table with dynamic rows
        self.inlet_table = QTableWidget(3, 2)
        self.inlet_table.setHorizontalHeaderLabels(["Date/Time", "Value"])
        self.inlet_table.verticalHeader().setVisible(False)
        self.inlet_table.setMinimumHeight(150)
        # Set column widths - make date/time column wider
        self.inlet_table.setColumnWidth(0, 200)  # Date/Time column
        self.inlet_table.setColumnWidth(1, 100)   # Value column
        
        # Default values - will be set after start_datetime is available
        # Store default hour offsets for later initialization
        self.inlet_default_hours = [0.0, 4.0, 8.0]
        self.inlet_default_values = [1.0, 0.7, 1.0]
        
        inlet_layout.addWidget(self.inlet_table)
        
        # Inlet table control buttons
        inlet_btn_layout = QHBoxLayout()
        inlet_btn_layout.setSpacing(15)  # Add spacing between buttons
        
        self.inlet_add_btn = QPushButton("➕  Add Row")
        self.inlet_add_btn.clicked.connect(lambda: self.add_table_row(self.inlet_table))
        self.inlet_add_btn.setToolTip("Add a new time point")
        
        self.inlet_remove_btn = QPushButton("➖  Remove Row")
        self.inlet_remove_btn.clicked.connect(lambda: self.remove_table_row(self.inlet_table))
        self.inlet_remove_btn.setToolTip("Remove selected row")
        
        self.inlet_clear_btn = QPushButton("🗑️  Clear All")
        self.inlet_clear_btn.clicked.connect(lambda: self.clear_table(self.inlet_table))
        self.inlet_clear_btn.setToolTip("Clear all rows")
        
        self.inlet_import_btn = QPushButton("📥  Import CSV")
        self.inlet_import_btn.clicked.connect(lambda: self.import_boundary_csv(self.inlet_table))
        self.inlet_import_btn.setToolTip("Import boundary conditions from CSV file")
        
        inlet_btn_layout.addWidget(self.inlet_add_btn)
        inlet_btn_layout.addWidget(self.inlet_import_btn)
        inlet_btn_layout.addWidget(self.inlet_remove_btn)
        inlet_btn_layout.addWidget(self.inlet_clear_btn)
        inlet_btn_layout.addStretch()
        
        inlet_layout.addSpacing(10)
        inlet_layout.addLayout(inlet_btn_layout)
        inlet_layout.addSpacing(10)
        
        # Transition time input (in hours)
        trans_layout = QHBoxLayout()
        self.inlet_transition_input = self.create_input_row(
            "Transition Time (hours):", 0.167, 0.001, 24.0, 3,
            "Duration of transition between flow levels in hours"
        )
        trans_layout.addLayout(self.inlet_transition_input['layout'])
        
        self.inlet_individual_check = QCheckBox("Define individual transitions in table")
        self.inlet_individual_check.toggled.connect(lambda checked: self.on_individual_transition_changed(checked, self.inlet_table, self.inlet_transition_input))
        trans_layout.addSpacing(20)
        trans_layout.addWidget(self.inlet_individual_check)
        trans_layout.addStretch()
        
        inlet_layout.addLayout(trans_layout)
        
        self.inlet_group.setLayout(inlet_layout)
        layout.addWidget(self.inlet_group)
        
        # Outlet boundary group
        self.outlet_group = QGroupBox("Outlet Boundary Conditions")
        outlet_layout = QVBoxLayout()
        
        # Outlet table with dynamic rows
        self.outlet_table = QTableWidget(2, 2)
        self.outlet_table.setHorizontalHeaderLabels(["Date/Time", "Value"])
        self.outlet_table.verticalHeader().setVisible(False)
        self.outlet_table.setMinimumHeight(120)
        # Set column widths - make date/time column wider
        self.outlet_table.setColumnWidth(0, 200)  # Date/Time column
        self.outlet_table.setColumnWidth(1, 100)   # Value column
        
        # Default values - will be set after start_datetime is available
        # Store default hour offsets for later initialization
        self.outlet_default_hours = [0.0, 6.0]
        self.outlet_default_values = [1.0, 1.2]
        
        outlet_layout.addWidget(self.outlet_table)
        
        # Outlet table control buttons
        outlet_btn_layout = QHBoxLayout()
        outlet_btn_layout.setSpacing(15)  # Add spacing between buttons
        
        self.outlet_add_btn = QPushButton("➕  Add Row")
        self.outlet_add_btn.clicked.connect(lambda: self.add_table_row(self.outlet_table))
        self.outlet_add_btn.setToolTip("Add a new time point")
        
        self.outlet_remove_btn = QPushButton("➖  Remove Row")
        self.outlet_remove_btn.clicked.connect(lambda: self.remove_table_row(self.outlet_table))
        self.outlet_remove_btn.setToolTip("Remove selected row")
        
        self.outlet_clear_btn = QPushButton("🗑️  Clear All")
        self.outlet_clear_btn.clicked.connect(lambda: self.clear_table(self.outlet_table))
        self.outlet_clear_btn.setToolTip("Clear all rows")
        
        self.outlet_import_btn = QPushButton("📥  Import CSV")
        self.outlet_import_btn.clicked.connect(lambda: self.import_boundary_csv(self.outlet_table))
        self.outlet_import_btn.setToolTip("Import boundary conditions from CSV file")
        
        outlet_btn_layout.addWidget(self.outlet_add_btn)
        outlet_btn_layout.addWidget(self.outlet_import_btn)
        outlet_btn_layout.addWidget(self.outlet_remove_btn)
        outlet_btn_layout.addWidget(self.outlet_clear_btn)
        outlet_btn_layout.addStretch()
        
        outlet_layout.addSpacing(10)
        outlet_layout.addLayout(outlet_btn_layout)
        outlet_layout.addSpacing(10)
        
        # Transition time input (in hours)
        out_trans_layout = QHBoxLayout()
        self.outlet_transition_input = self.create_input_row(
            "Transition Time (hours):", 0.5, 0.001, 24.0, 3,
            "Duration of transition between flow levels in hours"
        )
        out_trans_layout.addLayout(self.outlet_transition_input['layout'])
        
        self.outlet_individual_check = QCheckBox("Define individual transitions in table")
        self.outlet_individual_check.toggled.connect(lambda checked: self.on_individual_transition_changed(checked, self.outlet_table, self.outlet_transition_input))
        out_trans_layout.addSpacing(20)
        out_trans_layout.addWidget(self.outlet_individual_check)
        out_trans_layout.addStretch()
        
        outlet_layout.addLayout(out_trans_layout)
        
        self.outlet_group.setLayout(outlet_layout)
        layout.addWidget(self.outlet_group)
        
        # Initially disable boundary tables (auto mode)
        self.inlet_group.setEnabled(False)
        self.outlet_group.setEnabled(False)
        
        layout.addStretch()
        return widget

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

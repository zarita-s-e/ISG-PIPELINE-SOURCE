# ==============================================================================
# PIPELINE TAB MIXIN
# ------------------------------------------------------------------------------
# Defines the geometric and mechanical parameters of the transmission pipeline. 
# Loads complex 3D elevation maps from CSV files to correctly compute hydrostatic 
# head effects during the numerical PDE integration.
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

class PipelineTabMixin:
    """
    A GUI mixin class for pipeline physical parameters (Diameter, Roughness, Nodes)
    and arbitrary spatial elevation profiles.
    """
    
    def create_pipeline_tab(self):
        """Create pipeline configuration tab with elevation file upload."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)  # Add margins
        layout.setSpacing(15)  # Add spacing between groups
        
        # Physical properties group
        phys_group = QGroupBox("Pipeline Physical Properties")
        phys_layout = QVBoxLayout()
        
        # Diameter
        self.diameter_input = self.create_input_row(
            "Diameter (m):", 1.2192, 0.1, 5.0, 4,
            "Internal pipe diameter (1.2192m = 48 inches)"
        )
        phys_layout.addLayout(self.diameter_input['layout'])
        
        # Roughness
        self.roughness_input = self.create_input_row(
            "Roughness (mm):", 0.045, 0.001, 1.0, 4,
            "Absolute pipe wall roughness (typical: 0.045mm for steel)"
        )
        phys_layout.addLayout(self.roughness_input['layout'])
        
        # Number of nodes
        self.nodes_input = self.create_spinbox_row(
            "Number of Nodes:", 80, 10, 500,
            "Spatial discretization points (more = slower but more accurate)"
        )
        phys_layout.addLayout(self.nodes_input['layout'])
        
        phys_group.setLayout(phys_layout)
        layout.addWidget(phys_group)
        
        # Elevation profile group
        elev_group = QGroupBox("Elevation Profile")
        elev_layout = QVBoxLayout()
        
        # File upload button
        file_btn_layout = QHBoxLayout()
        file_btn_layout.setSpacing(15)  # Add spacing between buttons
        self.elevation_file_btn = QPushButton("📁  Load Elevation CSV")
        self.elevation_file_btn.clicked.connect(self.load_elevation_file)
        self.elevation_file_btn.setToolTip("Load elevation profile from CSV (columns: x, z)")
        
        self.elevation_file_label = QLabel("No file loaded")
        self.elevation_file_label.setStyleSheet("color: #aaa; font-style: italic;")
        
        file_btn_layout.addWidget(self.elevation_file_btn)
        file_btn_layout.addWidget(self.elevation_file_label)
        file_btn_layout.addStretch()
        
        elev_layout.addSpacing(10)
        elev_layout.addLayout(file_btn_layout)
        elev_layout.addSpacing(10)
        
        # Elevation table (styled to match boundary conditions tables)
        self.elevation_table = QTableWidget(0, 2)
        self.elevation_table.setHorizontalHeaderLabels(["Distance (m)", "Elevation (m)"])
        self.elevation_table.verticalHeader().setVisible(False)  # Hide row numbers like boundary tables
        self.elevation_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.elevation_table.setMinimumHeight(150)  # Match boundary table height
        self.elevation_table.setToolTip("Elevation profile data. Load from CSV or enter manually.")
        elev_layout.addWidget(self.elevation_table)
        
        # Table control buttons
        elev_btn_layout = QHBoxLayout()
        elev_btn_layout.setSpacing(15)  # Add spacing between buttons
        
        self.elev_add_btn = QPushButton("➕  Add Row")
        self.elev_add_btn.clicked.connect(lambda: self.add_elevation_row())
        self.elev_add_btn.setToolTip("Add a new elevation point")
        
        self.elev_remove_btn = QPushButton("➖  Remove Row")
        self.elev_remove_btn.clicked.connect(lambda: self.remove_table_row(self.elevation_table))
        self.elev_remove_btn.setToolTip("Remove selected row")
        
        self.elev_clear_btn = QPushButton("🗑️  Clear All")
        self.elev_clear_btn.clicked.connect(lambda: self.clear_elevation_table())
        self.elev_clear_btn.setToolTip("Clear all elevation data")
        
        elev_btn_layout.addWidget(self.elev_add_btn)
        elev_btn_layout.addWidget(self.elev_remove_btn)
        elev_btn_layout.addWidget(self.elev_clear_btn)
        elev_btn_layout.addStretch()
        
        elev_layout.addSpacing(10)
        elev_layout.addLayout(elev_btn_layout)
        elev_layout.addSpacing(10)
        
        # Info label
        elev_info = QLabel("⚠️     Required: CSV must contain 'x' and 'z' columns")
        elev_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        elev_layout.addWidget(elev_info)
        
        elev_group.setLayout(elev_layout)
        layout.addWidget(elev_group)
        
        # Initialize variables
        self.elevation_file_path = None
        
        layout.addStretch()
        return widget

    def load_elevation_file(self):
        """Load and validate a CSV containing (x, z) coordinates for hydrostatic terms."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Elevation Profile CSV",
            self.get_repo_path("Elevation Survey"),
            "CSV Files (*.csv);;All Files (*)"
        )
        
        if file_path:
            try:
                # Read CSV
                df = pd.read_csv(file_path)
                
                # Validate columns
                if 'x' not in df.columns or 'z' not in df.columns:
                    raise ValueError("CSV must contain 'x' and 'z' columns")
                
                # Validate data types
                x_data = df['x'].astype(float).values
                z_data = df['z'].astype(float).values
                
                # Check for valid values
                if not np.all(np.isfinite(x_data)) or not np.all(np.isfinite(z_data)):
                    raise ValueError("CSV contains invalid (NaN or Inf) values")
                
                if len(x_data) < 2:
                    raise ValueError("CSV must contain at least 2 elevation points")
                
                # Clear existing table
                self.elevation_table.setRowCount(0)
                
                # Populate table
                for x, z in zip(x_data, z_data):
                    row = self.elevation_table.rowCount()
                    self.elevation_table.insertRow(row)
                    self.elevation_table.setItem(row, 0, QTableWidgetItem(f"{x:.3f}"))
                    self.elevation_table.setItem(row, 1, QTableWidgetItem(f"{z:.3f}"))
                
                # Store file path
                self.elevation_file_path = file_path
                
                # Update label
                filename = Path(file_path).name
                self.elevation_file_label.setText(f"  ✔  {filename} ({len(x_data)} points)")
                self.elevation_file_label.setStyleSheet("color: #00ff00; font-weight: bold;")
                
                self.output_text.append(f"✅ Imported {len(x_data)} rows into Elevation table from {filename}")
                self.output_text.append(f"  Points: {len(x_data)}")
                self.output_text.append(f"  Distance range: {x_data.min():.1f} - {x_data.max():.1f} m")
                self.output_text.append(f"  Elevation range: {z_data.min():.1f} - {z_data.max():.1f} m\n")
                
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error Loading Elevation File",
                    f"Failed to load elevation profile:\n{str(e)}"
                )
                self.elevation_file_label.setText("✗ Load failed")
                self.elevation_file_label.setStyleSheet("color: #ff5555;")

    def add_elevation_row(self):
        """Helper to append a manual elevation coordinate pair."""
        row_count = self.elevation_table.rowCount()
        self.elevation_table.insertRow(row_count)
        
        # Set default values
        if row_count > 0:
            try:
                last_x = float(self.elevation_table.item(row_count - 1, 0).text())
                default_x = last_x + 100.0
            except (ValueError, AttributeError):
                default_x = 0.0
        else:
            default_x = 0.0
        
        self.elevation_table.setItem(row_count, 0, QTableWidgetItem(f"{default_x:.3f}"))
        self.elevation_table.setItem(row_count, 1, QTableWidgetItem("0.0"))
        
        self.elevation_table.selectRow(row_count)

    def clear_elevation_table(self):
        """Purge the elevation matrix from the GUI state."""
        if self.elevation_table.rowCount() > 0:
            reply = QMessageBox.question(
                self, 'Clear Confirmation',
                f'Remove all {self.elevation_table.rowCount()} elevation points?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                self.elevation_table.setRowCount(0)
                self.elevation_file_path = None
                self.elevation_file_label.setText("No file loaded")
                self.elevation_file_label.setStyleSheet("color: #aaa; font-style: italic;")

# ==============================================================================
# MAIN WINDOW APP
# ------------------------------------------------------------------------------
# Entry point for the pipeline transient simulator GUI. It orchestrates all the 
# mixins (Geometry, Fluid, Simulation, Boundary, Results, Export, etc.) into a 
# unified QMainWindow application. It integrates PyQt6 UI loops with backend 
# QThread asynchronous simulation execution and model calibration routines.
# ==============================================================================

import sys
import os
import json
import webbrowser
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QGroupBox,
    QLabel, QLineEdit, QPushButton, QTextEdit, QComboBox, QCheckBox,
    QScrollArea, QSpinBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem,
    QSplitter, QMessageBox, QFileDialog, QHeaderView, QDateTimeEdit, QGridLayout,
    QSpacerItem, QSizePolicy, QProgressDialog, QApplication, QDialog
)
from PyQt6.QtCore import Qt, QTimer, QDateTime, QUrl
from PyQt6.QtGui import QPalette, QColor, QFont, QPixmap, QDesktopServices, QPainter, QPen
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from GUI.tabs.pipeline import PipelineTabMixin
from GUI.tabs.fluid import FluidTabMixin
from GUI.tabs.simulation import SimulationTabMixin
from GUI.tabs.boundary import BoundaryTabMixin
from GUI.tabs.steady_state import SteadyStateMatchingTabMixin
from GUI.tabs.transient import TransientMatchingTabMixin
from GUI.tabs.results import ResultsTabMixin
from GUI.tabs.export import ExportTabMixin

import logging
from engine.utils import normalize_composition, NumpyEncoder
from GUI.threads import SimulationThread
from GUI.dialogs import CompositionDialog
import engine as ISG


class WaitDialog(QDialog):
    """
    A blocking modal dialog displayed during synchronous, heavy operations 
    that shouldn't be interrupted (e.g. exporting large CSVs or plotting).
    """
    def __init__(self, message, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Please Wait")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowTitleHint)
        self.setStyleSheet("""
            QDialog { background-color: #2b2b2b; color: #ffffff; }
            QLabel#MessageLabel { color: #ffffff; font-size: 11pt; }
            QLabel#IconLabel { font-size: 32pt; }
        """)
        layout = QHBoxLayout(self)
        
        self.icon_label = QLabel("⏳")
        self.icon_label.setObjectName("IconLabel")
        layout.addWidget(self.icon_label)
        
        self.label = QLabel(message)
        self.label.setObjectName("MessageLabel")
        layout.addWidget(self.label)
        self.resize(300, 100)


class PipelineSimulatorGUI(QMainWindow, PipelineTabMixin, FluidTabMixin, SimulationTabMixin, BoundaryTabMixin, SteadyStateMatchingTabMixin, TransientMatchingTabMixin, ResultsTabMixin, ExportTabMixin):
    """
    Main GUI window for pipeline simulator.
    Inherits from QMainWindow and multiple Mixin classes to modularize 
    the massive UI into discrete functional tabs.
    """

    def __init__(self):
        super().__init__()
        self.results = None
        self.simulation_thread = None
        self.inlet_file_path = None
        self.outlet_file_path = None
        self.ss_file_path = None
        self.tm_file_path = None
        self.init_ui()

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Pipeline Transient Flow Simulator")
        self.setGeometry(100, 100, 1400, 900)
        
        # Apply dark theme
        self.apply_dark_theme()
        
        # Create main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter = splitter
        
        # Left panel: Input controls
        left_panel = self.create_input_panel()
        splitter.addWidget(left_panel)
        
        # Right panel: Output display
        right_panel = self.create_output_panel()
        right_panel.setMinimumWidth(420)
        splitter.addWidget(right_panel)
        
        # Set initial sizes (66% inputs, 34% output so all 8 tabs fit cleanly at 10pt Fusion with zero horizontal clipping)
        splitter.setSizes([930, 470])
        
        main_layout.addWidget(splitter)
        
        # Initialize boundary condition tables with datetime widgets
        self.initialize_boundary_tables()

    def initialize_boundary_tables(self):
        """Initialize boundary condition tables with datetime widgets."""
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        
        # Initialize inlet table
        for i, (hours, value) in enumerate(zip(self.inlet_default_hours, self.inlet_default_values)):
            dt = start_dt + timedelta(hours=hours)
            # Convert Python datetime to QDateTime
            qdt = QDateTime.fromSecsSinceEpoch(int(dt.timestamp()), Qt.TimeSpec.LocalTime)
            self.set_datetime_cell(self.inlet_table, i, 0, qdt)
            self.inlet_table.setItem(i, 1, QTableWidgetItem(str(value)))
        
        # Initialize outlet table
        for i, (hours, value) in enumerate(zip(self.outlet_default_hours, self.outlet_default_values)):
            dt = start_dt + timedelta(hours=hours)
            # Convert Python datetime to QDateTime
            qdt = QDateTime.fromSecsSinceEpoch(int(dt.timestamp()), Qt.TimeSpec.LocalTime)
            self.set_datetime_cell(self.outlet_table, i, 0, qdt)
            self.outlet_table.setItem(i, 1, QTableWidgetItem(str(value)))

        # Setup timer for simulation readiness status
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.check_simulation_readiness)
        self.status_timer.start(500)

    def apply_dark_theme(self):
        """Apply dark color scheme to the application."""
        palette = QPalette()
        
        # Dark colors
        palette.setColor(QPalette.ColorRole.Window, QColor(30, 30, 30))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(220, 220, 220))
        palette.setColor(QPalette.ColorRole.Base, QColor(45, 45, 45))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(55, 55, 55))
        palette.setColor(QPalette.ColorRole.Text, QColor(220, 220, 220))
        palette.setColor(QPalette.ColorRole.Button, QColor(60, 60, 60))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(220, 220, 220))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
        
        self.setPalette(palette)
        
        # Set stylesheet for consistent dark theme across all containers and tabs
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #1e1e1e;
                color: #e0e0e0;
            }
            QScrollArea, QScrollArea > QWidget > QWidget {
                background-color: #1e1e1e;
                border: none;
            }
            QTabWidget::pane {
                border: 1px solid #4a4a4a;
                border-radius: 4px;
                background-color: #232323;
            }
            QTabBar::tab {
                background-color: #2d2d2d;
                color: #cccccc;
                border: 1px solid #4a4a4a;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                padding: 5px 8px;
                margin-right: 2px;
                font-size: 9pt;
            }
            QTabBar::tab:selected {
                background-color: #3a3a3a;
                color: #ffffff;
                font-weight: bold;
            }
            QTabBar::tab:hover {
                background-color: #353535;
            }
            QLabel, QCheckBox {
                color: #e0e0e0;
                background-color: transparent;
            }
            QGroupBox {
                background-color: #252526;
                color: #f0f0f0;
                border: 1px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #f0f0f0;
            }
            QPushButton {
                background-color: #4a4a4a;
                color: #ffffff;
                border: 1px solid #666;
                border-radius: 4px;
                padding: 5px 10px;
                min-height: 24px;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #3a3a3a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                color: #666;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #333333;
                color: #ffffff;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 3px 5px;
                min-height: 20px;
            }
            QComboBox QAbstractItemView {
                background-color: #2d2d2d;
                color: #ffffff;
                selection-background-color: #2a82da;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border: 1px solid #2a82da;
            }
            QTextEdit {
                background-color: #1a1a1a;
                color: #dcdcdc;
                border: 1px solid #555;
                border-radius: 3px;
            }
            QTableWidget {
                background-color: #2d2d2d;
                color: #e0e0e0;
                alternate-background-color: #363636;
                gridline-color: #555;
            }
            QHeaderView::section {
                background-color: #3c3c3c;
                color: #f0f0f0;
                border: 1px solid #555;
                padding: 4px;
            }
            QToolTip {
                background-color: #3a3a3a;
                color: #ffffff;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 5px;
            }
            QDateTimeEdit {
                background-color: #333333;
                color: #ffffff;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 3px 5px;
                min-height: 20px;
            }
            QDateTimeEdit:focus {
                border: 1px solid #2a82da;
            }
            QDateTimeEdit::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 20px;
                border-left: 1px solid #555;
                background-color: #4a4a4a;
            }
            QDateTimeEdit::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 6px solid #dcdcdc;
                width: 0px;
                height: 0px;
            }
        """)

    def load_logo_pixmap(self, filename="assets/In-Salah-Gas.png"):
        """Load the logo pixmap once; handle missing file gracefully."""
        try:
            # Try relative to script directory
            base_dir = os.path.dirname(os.path.abspath(__file__))
            path = os.path.join(base_dir, filename)
        except Exception:
            path = filename

        if not os.path.exists(path):
            # fallback: try current working dir
            if os.path.exists(filename):
                path = filename
            else:
                return None

        try:
            pix = QPixmap(path)
            if pix.isNull():
                return None
            return pix
        except Exception:
            return None

    def get_repo_path(self, subfolder=None):
        """Get absolute path to repository root or a subfolder within it."""
        try:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if subfolder:
                return os.path.join(base_dir, subfolder)
            return base_dir
        except Exception:
            # Fallback to current working directory
            if subfolder:
                return os.path.join(os.getcwd(), subfolder)
            return os.getcwd()

    def get_relative_path(self, file_path):
        """Attempt to convert an absolute path to a relative path against repo root."""
        if not file_path:
            return None
        repo_root = self.get_repo_path()
        try:
            abs_repo = os.path.abspath(repo_root)
            abs_file = os.path.abspath(file_path)
            if abs_file.startswith(abs_repo):
                return os.path.relpath(abs_file, abs_repo).replace('\\', '/')
            return file_path
        except Exception:
            return file_path

    def update_logo_size(self, coef: float):
        """Rescale the logo according to coef (keeps aspect ratio)."""
        if not hasattr(self, 'original_logo_pixmap') or self.original_logo_pixmap is None:
            return
        # Base height (px) to scale from — adjust this if you want a different default base height
        base_height = 64
        new_height = max(8, int(base_height * float(coef)))
        scaled = self.original_logo_pixmap.scaledToHeight(new_height, Qt.TransformationMode.SmoothTransformation)
        self.logo_label.setPixmap(scaled)

    def create_input_panel(self):
        """Create the left panel with input controls, plus fixed-size logo + title header."""
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(500)

        container = QWidget()
        layout = QVBoxLayout(container)

        # ---------------------------
        # Header: Title + Logo (right-top)
        # ---------------------------
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)

        # Reduce vertical height and tighten margins
        header_layout.setContentsMargins(6, 2, 6, 2)   # top/bottom smaller
        header_layout.setSpacing(14)  # x-padding between title and logo
        header_layout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

        # Optionally force the header row to stay compact
        header_widget.setMinimumHeight(70)
        header_widget.setMaximumHeight(80)

        # Title label (placed left of logo)
        title_label = QLabel("ISG KBA-HRM PIPELINE\nver.18042026")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #e6e6e6;")  # readable on dark theme
        title_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)

        # Logo label (fixed size)
        self.logo_label = QLabel()
        self.logo_label.setContentsMargins(0, 0, 0, 0)
        self.logo_label.setScaledContents(False)

        self.original_logo_pixmap = self.load_logo_pixmap("assets/In-Salah-Gas-Bordered.png")
        if self.original_logo_pixmap is not None:
            base_height_px = 58  # Fit cleanly inside the 75 px header without vertical clipping
            pix = self.original_logo_pixmap.scaledToHeight(
                base_height_px, Qt.TransformationMode.SmoothTransformation
            )
            self.logo_label.setPixmap(pix)
        else:
            self.logo_label.setText("[Logo Missing]")
            self.logo_label.setStyleSheet("color: #ffcccc; font-size: 10px;")

        # Add widgets with horizontal padding
        header_layout.addWidget(title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header_layout.addSpacing(10)  # extra x-padding between title and logo
        header_layout.addWidget(self.logo_label, 0, Qt.AlignmentFlag.AlignRight)

        layout.addWidget(header_widget)


        # ---------------------------
        # Tabs (unchanged)
        # ---------------------------
        tabs = QTabWidget()

        # Tab 1: Pipeline Configuration -> Geometry
        tabs.addTab(self.create_pipeline_tab(), "Geometry")

        # Tab 2: Fluid Configuration
        tabs.addTab(self.create_fluid_tab(), "Fluid")

        # Tab 3: Simulation (Merged Operating + Simulation)
        tabs.addTab(self.create_simulation_tab(), "Simulation")

        # Tab 4: Boundary Conditions
        tabs.addTab(self.create_boundary_tab(), "Boundary Conditions")

        # Tab 5: Steady State Matching
        tabs.addTab(self.create_steady_state_matching_tab(), "Steady State Matching")

        # Tab 6: Transient Matching
        tabs.addTab(self.create_transient_matching_tab(), "Transient Matching")

        # Tab 7: Results Visualization
        tabs.addTab(self.create_results_tab(), "Results")

        # Tab 8: Export Data
        tabs.addTab(self.create_export_tab(), "Export")

        layout.addWidget(tabs)

        # Control buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)  # Add spacing between buttons
        button_layout.setContentsMargins(15, 15, 15, 15)  # Add margins around buttons

        self.run_button = QPushButton("▶ Run Simulation")
        self.run_button.setStyleSheet("""
            QPushButton {
                background-color: #2a7a2a;
                font-weight: bold;
                font-size: 14px;
                min-height: 35px;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
            QPushButton:disabled {
                background-color: #2a4a2a;
            }
        """)
        self.run_button.clicked.connect(self.run_simulation)

        self.reset_button = QPushButton("🔄 Reset to Defaults")
        self.reset_button.clicked.connect(self.reset_to_defaults)

        self.import_config_button = QPushButton("📥 Import Config")
        self.import_config_button.clicked.connect(self.import_configuration)
        self.import_config_button.setToolTip("Load simulation configuration from file")

        self.export_config_button = QPushButton("💾 Export Config")
        self.export_config_button.clicked.connect(self.export_configuration)
        self.export_config_button.setToolTip("Save current simulation configuration to file")

        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.reset_button)
        button_layout.addWidget(self.import_config_button)
        button_layout.addWidget(self.export_config_button)

        layout.addLayout(button_layout)
        scroll_area.setWidget(container)
        
        return scroll_area

    def add_table_row(self, table):
        """Add a new row to the table with datetime widget."""
        row_count = table.rowCount()
        table.insertRow(row_count)
        
        # Check if this is the steady state matching table which does not use datetimes
        if hasattr(self, 'ss_matching_table') and table is self.ss_matching_table:
            for col in range(table.columnCount()):
                table.setItem(row_count, col, QTableWidgetItem("0.0"))
            return
        
        # Get start datetime
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        
        # Set default datetime: use last time + 1 hour, or start if table was empty
        if row_count > 0:
            try:
                last_dt = self.get_datetime_from_cell(table, row_count - 1, 0)
                if last_dt:
                    default_dt = last_dt + timedelta(hours=1.0)
                else:
                    default_dt = start_dt
            except:
                default_dt = start_dt
        else:
            default_dt = start_dt
        
        # Set datetime widget in first column
        # Convert Python datetime to QDateTime
        qdt = QDateTime.fromSecsSinceEpoch(int(default_dt.timestamp()), Qt.TimeSpec.LocalTime)
        self.set_datetime_cell(table, row_count, 0, qdt)
        
        # Set default value in second column
        table.setItem(row_count, 1, QTableWidgetItem("1.0"))
        
        # If 3 columns (individual transitions), set default transition
        if table.columnCount() > 2:
            # Get default from global input if possible
            if table == self.inlet_table:
                default_trans = str(self.inlet_transition_input['spinbox'].value())
            else:
                default_trans = str(self.outlet_transition_input['spinbox'].value())
            table.setItem(row_count, 2, QTableWidgetItem(default_trans))
        
        # Select the new row
        table.selectRow(row_count)

    def on_individual_transition_changed(self, checked, table, global_input_row):
        """Handle individual transition checkbox toggle."""
        if checked:
            # Add 3rd column for individual transitions
            table.setColumnCount(3)
            # Re-set header labels because setColumnCount(3) might reset them
            table.setHorizontalHeaderLabels(["Date/Time", "Value", "Transition (h)"])
            table.setColumnWidth(2, 120)
            
            # Populate 3rd column for existing rows with global value
            global_val = str(global_input_row['spinbox'].value())
            for row in range(table.rowCount()):
                if not table.item(row, 2):
                    table.setItem(row, 2, QTableWidgetItem(global_val))
            
            # Disable global input
            global_input_row['spinbox'].setEnabled(False)
            if 'label' in global_input_row and global_input_row['label'] is not None:
                global_input_row['label'].setEnabled(False)
        else:
            # Revert to 2 columns
            table.setColumnCount(2)
            table.setHorizontalHeaderLabels(["Date/Time", "Value"])
            
            # Enable global input
            global_input_row['spinbox'].setEnabled(True)
            if 'label' in global_input_row and global_input_row['label'] is not None:
                global_input_row['label'].setEnabled(True)

    def remove_table_row(self, table):
        """Remove selected row from the table."""
        current_row = table.currentRow()
        
        if current_row >= 0:
            # Confirm if this is the last row
            if table.rowCount() == 1:
                reply = QMessageBox.question(
                    self, 'Remove Last Row',
                    'This will remove the last row. At least one time point is recommended. Continue?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )
                if reply == QMessageBox.StandardButton.No:
                    return
            
            table.removeRow(current_row)
            
            # Select next available row
            if table.rowCount() > 0:
                new_row = min(current_row, table.rowCount() - 1)
                table.selectRow(new_row)
        else:
            QMessageBox.information(
                self, 'No Selection',
                'Please select a row to remove.'
            )

    def clear_table(self, table):
        """Clear all rows from the table."""
        if table.rowCount() > 0:
            reply = QMessageBox.question(
                self, 'Clear Confirmation',
                f'Remove all {table.rowCount()} rows from the table?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                table.setRowCount(0)

    def sort_table_by_time(self, table):
        """Sort table rows by time column (useful for user convenience)."""
        if table.rowCount() <= 1:
            return
        
        # Extract data
        data = []
        for row in range(table.rowCount()):
            try:
                time = float(table.item(row, 0).text())
                value = float(table.item(row, 1).text())
                data.append((time, value))
            except (ValueError, AttributeError):
                continue
        
        # Sort by time
        data.sort(key=lambda x: x[0])
        
        # Clear and repopulate
        table.setRowCount(0)
        for time, value in data:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(time)))
            table.setItem(row, 1, QTableWidgetItem(str(value)))

    def on_datetime_changed(self):
        """Handle datetime changes - validate and update duration display."""
        try:
            start_dt = self.start_datetime.dateTime().toPyDateTime()
            end_dt = self.end_datetime.dateTime().toPyDateTime()
            
            # Check if end is after start
            if end_dt <= start_dt:
                self.simulation_duration_label.setText("⚠️ Error: End time must be after start time")
                self.simulation_duration_label.setStyleSheet("color: #ff0000; font-weight: bold; padding: 5px;")
                return
            
            # Calculate duration
            time_delta = end_dt - start_dt
            duration_hours = time_delta.total_seconds() / 3600.0
            
            # Update label
            self.simulation_duration_label.setText(f"Total Duration: {duration_hours:.2f} hours")
            self.simulation_duration_label.setStyleSheet("color: #00ff00; font-weight: bold; padding: 5px;")
            
        except Exception as e:
            self.simulation_duration_label.setText(f"⚠️ Error: {str(e)}")
            self.simulation_duration_label.setStyleSheet("color: #ff0000; font-weight: bold; padding: 5px;")

    def create_output_panel(self):
        """Create the right panel with output display."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Title
        title = QLabel("Simulation Output")
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)
        
        layout.addSpacing(15) # Padding between title and readiness section
        
        # Simulation Config Status
        self.status_group = QGroupBox("Status")
        self.status_group.setStyleSheet("""
            QGroupBox {
                border: 1px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                font-weight: bold;
            }
        """)
        
        status_layout = QGridLayout()
        status_layout.setSpacing(8)
        status_layout.setColumnStretch(1, 1) # Middle column stretches
        
        def create_status_row(row, name):
            cat = QLabel(name)
            cat.setStyleSheet("font-weight: bold;")
            comment = QLabel("Evaluating...")
            comment.setStyleSheet("color: #aaaaaa; font-style: italic;")
            badge = QLabel("WAIT")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setMinimumWidth(80)
            
            status_layout.addWidget(cat, row, 0)
            status_layout.addWidget(comment, row, 1)
            status_layout.addWidget(badge, row, 2)
            
            return cat, comment, badge
            
        self.status_geometry_row = create_status_row(0, "Geometry")
        self.status_fluid_row = create_status_row(1, "Fluid")
        self.status_settings_row = create_status_row(2, "Settings")
        self.status_bc_row = create_status_row(3, "Boundaries")
        
        # Spacer
        status_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed), 4, 0)
        
        # Overall
        self.status_overall_row = create_status_row(5, "Overall")
        
        # Spacer between Overall and Results
        status_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed), 6, 0)
        
        # Results
        self.status_results_row = create_status_row(7, "Results")
        self.status_results_row[1].setText("Waiting for simulation...")
        self.status_results_row[2].setText("NO DATA")
        self.status_results_row[2].setStyleSheet("background-color: #555555; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")
        
        self.export_paths_only_cb = QCheckBox("Save data as file paths only (keeps config small)")
        self.export_paths_only_cb.setChecked(True)
        self.export_paths_only_cb.setStyleSheet("color: #88ccff; font-style: italic;")
        # Add spacer between Results and checkbox
        status_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed), 8, 0)
        
        # Add checkbox spanning across columns
        status_layout.addWidget(self.export_paths_only_cb, 9, 0, 1, 3)
        
        self.status_group.setLayout(status_layout)
        layout.addWidget(self.status_group)
        
        # Output text area

        # General Information Status
        layout.addSpacing(15)
        self.info_group = QGroupBox("General")
        self.info_group.setStyleSheet("""
            QGroupBox {
                border: 1px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                font-weight: bold;
            }
        """)
        
        info_layout = QGridLayout()
        info_layout.setSpacing(8)
        info_layout.setColumnStretch(1, 1)
        
        def create_info_row(row, name):
            cat = QLabel(name)
            cat.setStyleSheet("font-weight: bold; color: #aaaaaa;")
            val = QLabel("-")
            val.setAlignment(Qt.AlignmentFlag.AlignRight)
            val.setStyleSheet("color: #ffffff;")
            
            info_layout.addWidget(cat, row, 0)
            info_layout.addWidget(val, row, 1)
            
            return val
            
        self.info_length = create_info_row(0, "Pipeline Length:")
        self.info_diameter = create_info_row(1, "Diameter:")
        self.info_roughness = create_info_row(2, "Roughness:")
        self.info_nodes = create_info_row(3, "Nodes:")
        self.info_fluid = create_info_row(4, "Fluid:")
        self.info_fluid.setWordWrap(True)
        self.info_fluid.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info_duration = create_info_row(5, "Duration:")
        
        # Initial Conditions Label
        init_cond_label = QLabel("Initial Conditions:")
        init_cond_label.setStyleSheet("font-weight: bold; color: #aaaaaa; padding-top: 5px;")
        info_layout.addWidget(init_cond_label, 6, 0, 1, 2)

        self.info_p_in = create_info_row(7, "Inlet Pressure:")
        self.info_p_out = create_info_row(8, "Outlet Pressure:")
        self.info_t_in = create_info_row(9, "Inlet Temperature:")
        self.info_t_out = create_info_row(10, "Outlet Temperature:")
        
        # Add padding after outlet temp
        info_layout.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed), 11, 0)
        
        self.info_group.setLayout(info_layout)
        layout.addWidget(self.info_group)
        
        # Spacer between General and Output text
        layout.addSpacing(25)

        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setFont(QFont("Courier", 10))
        self.output_text.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.output_text.setPlaceholderText("Simulation output will appear here...")
        layout.addWidget(self.output_text)
        
        return widget

    def check_simulation_readiness(self):
        """Update simulation readiness status indicators."""
        def set_status(row_tuple, is_ok, reason=""):
            cat, comment, badge = row_tuple
            if is_ok:
                badge.setText("OK")
                badge.setStyleSheet("background-color: #2d7a2d; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")
                comment.setText("")
            else:
                badge.setText("NOT OK")
                badge.setStyleSheet("background-color: #a83232; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")
                comment.setText(reason)

        # Fluid Status
        fluid_ok = True
        fluid_reasons = []
        if not getattr(self, 'pvt_file_path', None):
            fluid_ok = False
            fluid_reasons.append("Missing PVT file")
        if not getattr(self, 'gas_composition', None):
            fluid_ok = False
            fluid_reasons.append("Missing Gas Composition")
            
        set_status(self.status_fluid_row, fluid_ok, ", ".join(fluid_reasons))

        # Geometry Status
        geo_ok = True
        geo_reasons = []
        if not hasattr(self, 'diameter_input') or self.diameter_input['spinbox'].value() <= 0:
            geo_ok = False
            geo_reasons.append("Invalid diameter")
        if not hasattr(self, 'nodes_input') or self.nodes_input['spinbox'].value() <= 0:
            geo_ok = False
            geo_reasons.append("Invalid nodes")
        if not hasattr(self, 'elevation_table') or not self.get_table_data(self.elevation_table):
            geo_ok = False
            geo_reasons.append("Missing elevation data")
            
        set_status(self.status_geometry_row, geo_ok, ", ".join(geo_reasons))

        # Boundaries Status
        bc_ok = True
        bc_reasons = []
        if hasattr(self, 'bc_mode_combo'):
            bc_mode_index = self.bc_mode_combo.currentIndex()
            if bc_mode_index in [1, 2]: # multiplier or absolute
                if not self.get_table_data(self.inlet_table):
                    bc_ok = False
                    bc_reasons.append("Missing inlet data")
                if not self.get_table_data(self.outlet_table):
                    bc_ok = False
                    bc_reasons.append("Missing outlet data")
            if hasattr(self, 'get_temp_bc_mode'):
                t_mode = self.get_temp_bc_mode()
                if t_mode == 'diurnal':
                    if self.diurnal_t_in_min.value() >= self.diurnal_t_in_max.value():
                        bc_ok = False
                        bc_reasons.append("Invalid KBA T corridor")
                    if self.diurnal_t_out_min.value() >= self.diurnal_t_out_max.value():
                        bc_ok = False
                        bc_reasons.append("Invalid HRM T corridor")
                elif t_mode == 'csv_lookahead' and getattr(self, 'thermal_scada_df', None) is None:
                    bc_ok = False
                    bc_reasons.append("Missing SCADA thermal CSV")
        else:
            bc_ok = False
            bc_reasons.append("Initializing...")
        
        set_status(self.status_bc_row, bc_ok, ", ".join(bc_reasons))
        
        # Settings Status
        set_ok = True
        set_reasons = []
        if hasattr(self, 'start_datetime') and hasattr(self, 'end_datetime'):
            start_dt = self.start_datetime.dateTime()
            end_dt = self.end_datetime.dateTime()
            if start_dt >= end_dt:
                set_ok = False
                set_reasons.append("End time must be after start time")
        else:
            set_ok = False
            set_reasons.append("Initializing...")
            
        set_status(self.status_settings_row, set_ok, ", ".join(set_reasons))
            
        # Overall Status
        if fluid_ok and geo_ok and bc_ok and set_ok:
            self.status_overall_row[2].setText("READY")
            self.status_overall_row[2].setStyleSheet("background-color: #00ff00; color: black; font-weight: bold; padding: 4px; border-radius: 4px;")
            self.status_overall_row[1].setText("")
        else:
            self.status_overall_row[2].setText("NOT READY")
            self.status_overall_row[2].setStyleSheet("background-color: #a83232; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")
            self.status_overall_row[1].setText("Simulation cannot start")

        # Update General Information
        try:
            # Length
            if getattr(self, 'elevation_file_path', None) and self.elevation_table.rowCount() > 0:
                length = float(self.elevation_table.item(self.elevation_table.rowCount()-1, 0).text())
                self.info_length.setText(f"{length/1000:.1f} km")
            else:
                self.info_length.setText("-")
                
            # Geometry
            self.info_diameter.setText(f"{self.diameter_input['spinbox'].value()*1000:.0f} mm")
            self.info_roughness.setText(f"{self.roughness_input['spinbox'].value():.3f} mm")
            self.info_nodes.setText(str(self.nodes_input['spinbox'].value()))
            
            # Fluid
            if getattr(self, 'gas_composition', None):
                top_comp = sorted(self.gas_composition.items(), key=lambda x: x[1], reverse=True)
                if top_comp:
                    comps_to_show = []
                    
                    def format_key(k):
                        if k == "CarbonDioxide": return "CO2"
                        if k == "Nitrogen": return "N2"
                        return k
                        
                    # Get top 3 that are not CO2 or N2
                    other_comps = [(k, v) for k, v in top_comp if k not in ["CarbonDioxide", "Nitrogen"]]
                    for k, v in other_comps[:3]:
                        if v > 0:
                            comps_to_show.append(f"{format_key(k)}({v:.0%})")
                            
                    # Always append CO2 and N2 with 2 decimal places
                    for k in ['CarbonDioxide', 'Nitrogen']:
                        v = self.gas_composition.get(k, 0)
                        if v > 0:
                            comps_to_show.append(f"{format_key(k)}({v:.2%})")
                                
                    # Truncate if too long (optional) but joining should be fine
                    self.info_fluid.setText(", ".join(comps_to_show))
                else:
                    self.info_fluid.setText("Mixed")
            else:
                self.info_fluid.setText("-")
                
            # Duration (move logically before Operating Conditions)
            start_dt = self.start_datetime.dateTime().toPyDateTime()
            end_dt = self.end_datetime.dateTime().toPyDateTime()
            if end_dt > start_dt:
                dur_h = (end_dt - start_dt).total_seconds() / 3600.0
                self.info_duration.setText(f"{dur_h:.2f} hrs")
            else:
                self.info_duration.setText("Invalid")
                
            # Operating Conditions
            self.info_p_in.setText(f"{self.p_inlet_input['spinbox'].value():.1f} barg")
            self.info_p_out.setText(f"{self.p_outlet_input['spinbox'].value():.1f} barg")
            self.info_t_in.setText(f"{self.t_inlet_input['spinbox'].value():.1f} °C")
            self.info_t_out.setText(f"{self.t_outlet_input['spinbox'].value():.1f} °C")
        except Exception as e:
            pass


    def create_input_row(self, label_text, default_value, min_val, max_val, decimals, tooltip=""):
        """Helper to create a labeled input row with QDoubleSpinBox."""
        layout = QHBoxLayout()
        layout.setSpacing(15)  # Increased spacing between components
        label = QLabel(label_text)
        label.setMinimumWidth(200)  # Increased for better alignment
        spinbox = QDoubleSpinBox()
        spinbox.setRange(min_val, max_val)
        spinbox.setDecimals(decimals)
        spinbox.setValue(default_value)
        spinbox.setSingleStep(10 ** (-decimals))
        spinbox.setFixedWidth(150)  # Fixed width for consistency
        spinbox.setAlignment(Qt.AlignmentFlag.AlignRight)  # Anchor to right
        if tooltip:
            spinbox.setToolTip(tooltip)
            label.setToolTip(tooltip)
        layout.addWidget(label)
        layout.addWidget(spinbox)
        layout.addStretch()  # Push to left
        return {'layout': layout, 'spinbox': spinbox, 'label': label}

    def create_spinbox_row(self, label_text, default_value, min_val, max_val, tooltip=""):
        """Helper to create a labeled input row with QSpinBox."""
        layout = QHBoxLayout()
        layout.setSpacing(15)  # Increased spacing between components
        label = QLabel(label_text)
        label.setMinimumWidth(200)  # Increased for better alignment
        spinbox = QSpinBox()
        spinbox.setRange(min_val, max_val)
        spinbox.setValue(default_value)
        spinbox.setFixedWidth(150)  # Fixed width for consistency
        spinbox.setAlignment(Qt.AlignmentFlag.AlignRight)  # Anchor to right
        if tooltip:
            spinbox.setToolTip(tooltip)
            label.setToolTip(tooltip)
        layout.addWidget(label)
        layout.addWidget(spinbox)
        layout.addStretch()  # Push to left
        return {'layout': layout, 'spinbox': spinbox, 'label': label}

    def on_bc_mode_changed(self, index):
        """Handle boundary condition mode change safely."""
        # Enable/disable flow boundary condition groups
        if hasattr(self, "inlet_group"):
            self.inlet_group.setEnabled(index != 0)
        if hasattr(self, "outlet_group"):
            self.outlet_group.setEnabled(index != 0)

        # Update table headers for clarity
        if index == 1:  # Multiplier mode
            self.inlet_table.horizontalHeaderItem(1).setText("Multiplier")
            self.outlet_table.horizontalHeaderItem(1).setText("Multiplier")
        elif index == 2:  # Absolute mode
            self.inlet_table.horizontalHeaderItem(1).setText("Flow (kg/s)")
            self.outlet_table.horizontalHeaderItem(1).setText("Flow (kg/s)")
        else:  # Auto
            self.inlet_table.horizontalHeaderItem(1).setText("Value")
            self.outlet_table.horizontalHeaderItem(1).setText("Value")

    def open_composition_dialog(self):
        """Open dialog to input gas composition."""
        dialog = CompositionDialog(self, self.gas_composition)
        
        # Execute dialog modally and check if accepted
        if dialog.exec() == QDialog.DialogCode.Accepted:
            composition = dialog.get_composition()
        else:
            composition = None
        
        if composition:
            self.gas_composition = composition
            
            # Update label with composition summary
            top_components = sorted(composition.items(), key=lambda x: x[1], reverse=True)[:3]
            comp_str = ", ".join([f"{comp}: {frac:.1%}" for comp, frac in top_components])
            self.composition_label.setText(f"  ✔  {comp_str}")
            self.composition_label.setStyleSheet("color: #00ff00; font-weight: bold;")
            
            # Enable PVT generate button
            self.pvt_generate_btn.setEnabled(True)
            
            self.output_text.append(f"✅ Gas composition defined:")
            for comp, frac in sorted(composition.items(), key=lambda x: x[1], reverse=True):
                self.output_text.append(f"  {comp}: {frac:.4%}")
            self.output_text.append("")

    def save_elevation_to_temp_csv(self) -> str:
        """Save elevation table data to temporary CSV file."""
        import tempfile
        
        # Extract data from table
        x_data = []
        z_data = []
        
        for row in range(self.elevation_table.rowCount()):
            try:
                x = float(self.elevation_table.item(row, 0).text())
                z = float(self.elevation_table.item(row, 1).text())
                x_data.append(x)
                z_data.append(z)
            except (ValueError, AttributeError) as e:
                raise ValueError(f"Elevation table row {row+1}: Invalid data - {str(e)}")
        
        # Create temporary CSV
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        df = pd.DataFrame({'x': x_data, 'z': z_data})
        df.to_csv(temp_file.name, index=False)
        temp_file.close()
        
        return temp_file.name

    def validate_elevation_data(self):
        """Validate elevation table data."""
        if self.elevation_table.rowCount() < 2:
            raise ValueError("Elevation profile must have at least 2 points")
        
        x_data = []
        z_data = []
        
        for row in range(self.elevation_table.rowCount()):
            try:
                x = float(self.elevation_table.item(row, 0).text())
                z = float(self.elevation_table.item(row, 1).text())
                
                if not np.isfinite(x) or not np.isfinite(z):
                    raise ValueError(f"Row {row+1}: Values must be finite numbers")
                
                x_data.append(x)
                z_data.append(z)
                
            except (ValueError, AttributeError) as e:
                raise ValueError(f"Elevation table row {row+1}: {str(e)}")
        
        # Check for monotonic x values
        if not all(x_data[i] < x_data[i+1] for i in range(len(x_data)-1)):
            raise ValueError("Distance values (x) must be strictly increasing")
        
        return np.array(x_data), np.array(z_data)

    def reset_to_defaults(self):
        """Reset all inputs to default values."""
        reply = QMessageBox.question(
            self, 'Reset Confirmation',
            'Reset all parameters to default values?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # Pipeline defaults
            self.diameter_input['spinbox'].setValue(1.2192)
            self.roughness_input['spinbox'].setValue(0.045)
            self.nodes_input['spinbox'].setValue(80)
            
            # Reset Results status
            self.status_results_row[1].setText("Waiting for simulation...")
            self.status_results_row[2].setText("NO DATA")
            self.status_results_row[2].setStyleSheet("background-color: #555555; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")

            # Clear elevation data
            self.elevation_table.setRowCount(0)
            self.elevation_file_path = None
            self.elevation_file_label.setText("No file loaded")
            self.elevation_file_label.setStyleSheet("color: #aaa; font-style: italic;")
            
            # Clear PVT file
            self.pvt_file_path = None
            self.pvt_file_label.setText("No file loaded")
            self.pvt_file_label.setStyleSheet("color: #aaa; font-style: italic;")
            self.loaded_fluid_name = None
            self.loaded_mixture_name = None
            
            # Reset gas composition to default
            self.gas_composition = {
                "Nitrogen": 0.021844,
                "CarbonDioxide": 0.000156,
                "Methane": 0.963636,
                "Ethane": 0.012160,
                "Propane": 0.001440,
                "IsoButane": 0.000175,
                "n-Butane": 0.000163,
                "Isopentane": 0.000066,
                "n-Pentane": 0.000020,
                "n-Hexane": 0.000035,
            }
            self.composition_label.setText("No composition defined")
            self.composition_label.setStyleSheet("color: #aaa; font-style: italic;")
            
            # Temperature defaults
            self.t_inlet_input['spinbox'].setValue(25.0)
            self.t_outlet_input['spinbox'].setValue(15.0)
            
            # Operating defaults
            self.mass_flow_input['spinbox'].setValue(160.0)
            self.p_inlet_input['spinbox'].setValue(69.0)
            self.p_outlet_input['spinbox'].setValue(62.0)
            
            # Simulation defaults - reset datetime to current time + 9 hours
            current_dt = QDateTime.currentDateTime()
            self.start_datetime.setDateTime(current_dt)
            default_end = current_dt.addSecs(9 * 3600)
            self.end_datetime.setDateTime(default_end)
            self.max_step_input['spinbox'].setValue(120.0)
            self.hrm_trip_pressure_input['spinbox'].setValue(40.0)
            self.rtol_input.setValue(1e-5)
            self.atol_input.setValue(1e-5)
            if hasattr(self, 'set_solver_method'):
                self.set_solver_method("RK45")
            if hasattr(self, 'set_thermal_mode'):
                self.set_thermal_mode("pchip_instant")
            self.use_cache_check.setChecked(True)
            
            # Boundary defaults
            self.bc_mode_combo.setCurrentIndex(0)
            if hasattr(self, 'set_temp_bc_mode'):
                self.set_temp_bc_mode("constant")
                self.diurnal_t_in_min.setValue(38.0)
                self.diurnal_t_in_max.setValue(54.0)
                self.diurnal_t_out_min.setValue(14.0)
                self.diurnal_t_out_max.setValue(22.5)
                self.diurnal_start_hour.setValue(0)
                self.diurnal_steady_prefix.setValue(0.5)
                self.diurnal_stochastic_scale.setValue(1.0)
                self.diurnal_seed.setValue(42)
                self.lookahead_t0_spin.setValue(120.0)
                self.set_lookahead_source("kalman")
                self.thermal_scada_df = None
                self.thermal_scada_file_path = None
                self.temp_csv_label.setText("No SCADA CSV loaded")
                self.temp_csv_label.setStyleSheet("color: #aaa; font-style: italic; font-size: 9pt;")
                self._render_empty_thermal_preview()
            
            # Reinitialize boundary tables with new datetime
            self.initialize_boundary_tables()
            
            self.output_text.append("\n✅ Reset to default values\n")

    def import_configuration(self, file_path=None):
        """Import simulation configuration from JSON file."""
        if not file_path:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Import Configuration",
                self.get_repo_path("configs"),
                "JSON Files (*.json);;All Files (*)"
            )
        
        if not file_path:
            return
        
        progress = WaitDialog("Please wait while loading configuration...", self)
        progress.setWindowTitle("Importing Configuration")
        progress.show()
        
        # Force a full paint event cycle before starting heavy work
        import time
        end_time = time.time() + 0.15
        while time.time() < end_time:
            QApplication.processEvents()
        
        def do_import():
            try:
                import json
                with open(file_path, 'r') as f:
                    config = json.load(f)
            
                # Set pipeline parameters
                if 'diameter' in config:
                    self.diameter_input['spinbox'].setValue(config['diameter'])
                if 'roughness' in config:
                    self.roughness_input['spinbox'].setValue(config['roughness'] * 1000)
                if 'n_nodes' in config:
                    self.nodes_input['spinbox'].setValue(config['n_nodes'])
            
                # Set operating conditions (convert back from Pa/K to barg/°C)
                P_atm_bar = 1.01325
                if 'p_inlet' in config:
                    p_in_barg = (config['p_inlet'] / 1e5) - P_atm_bar
                    self.p_inlet_input['spinbox'].setValue(p_in_barg)
                if 'p_outlet' in config:
                    p_out_barg = (config['p_outlet'] / 1e5) - P_atm_bar
                    self.p_outlet_input['spinbox'].setValue(p_out_barg)
                if 'T_inlet' in config:
                    T_in_C = config['T_inlet'] - 273.15
                    self.t_inlet_input['spinbox'].setValue(T_in_C)
                if 'T_outlet' in config:
                    T_out_C = config['T_outlet'] - 273.15
                    self.t_outlet_input['spinbox'].setValue(T_out_C)
                if 'mass_flow' in config:
                    self.mass_flow_input['spinbox'].setValue(config['mass_flow'])
            
                # Unified trip pressure key: accept both outlet_trip_pressure_barg (canonical)
                # and hrm_trip_pressure_barg (legacy alias). Precedence: outlet_trip_pressure_barg
                # when both are present and non-null.
                trip_barg = config.get('outlet_trip_pressure_barg')
                if trip_barg is None:
                    trip_barg = config.get('hrm_trip_pressure_barg')
                if trip_barg is not None:
                    self.hrm_trip_pressure_input['spinbox'].setValue(float(trip_barg))
            
                # Set simulation parameters
                if 'simulation_start_datetime' in config:
                    start_dt = datetime.fromisoformat(config['simulation_start_datetime'])
                    self.start_datetime.setDateTime(QDateTime.fromSecsSinceEpoch(int(start_dt.timestamp()), Qt.TimeSpec.LocalTime))
                if 't_end' in config and 'simulation_start_datetime' in config:
                    start_dt = datetime.fromisoformat(config['simulation_start_datetime'])
                    end_dt = start_dt + timedelta(seconds=config['t_end'])
                    self.end_datetime.setDateTime(QDateTime.fromSecsSinceEpoch(int(end_dt.timestamp()), Qt.TimeSpec.LocalTime))
                if 'max_step' in config:
                    self.max_step_input['spinbox'].setValue(config['max_step'])
                if 'rtol' in config:
                    self.rtol_input.setValue(config['rtol'])
                if 'atol' in config:
                    self.atol_input.setValue(config['atol'])
                if hasattr(self, 'set_solver_method'):
                    self.set_solver_method(config.get('method', 'RK45'))
                if hasattr(self, 'set_thermal_mode'):
                    self.set_thermal_mode(config.get('thermal_mode', 'pchip_instant'))
                if 'use_lru_cache' in config:
                    self.use_cache_check.setChecked(config['use_lru_cache'])

                # Restore thermal boundary settings (defaults gracefully for legacy JSONs)
                if hasattr(self, 'apply_thermal_bc_settings'):
                    if 'thermal_bc' in config and isinstance(config['thermal_bc'], dict):
                        self.apply_thermal_bc_settings(config['thermal_bc'])
                    else:
                        self.set_temp_bc_mode('constant')
            
                # Set boundary condition mode
                if 'bc_mode' in config:
                    bc_mode_map = {'auto': 0, 'multiplier': 1, 'absolute': 2}
                    self.bc_mode_combo.setCurrentIndex(bc_mode_map.get(config['bc_mode'], 0))
                
                    # First update transition spinboxes so file loading uses correct values
                    if 'inlet_transition' in config:
                        self.inlet_transition_input['spinbox'].setValue(config['inlet_transition'] / 3600.0)
                    if 'outlet_transition' in config:
                        self.outlet_transition_input['spinbox'].setValue(config['outlet_transition'] / 3600.0)

                # Load external files if paths are provided
                if 'pvt_file' in config and config['pvt_file']:
                    pvt_path = config['pvt_file']
                    if not os.path.exists(pvt_path):
                        if not os.path.isabs(pvt_path):
                            pvt_path = self.get_repo_path(pvt_path)
                        if not os.path.exists(pvt_path):
                            # Try to auto-resolve using just the basename in common folders
                            basename = os.path.basename(pvt_path)
                            for cand_dir in ['lookup_tables', 'data', 'configs', '']:
                                cand_path = self.get_repo_path(os.path.join(cand_dir, basename))
                                if os.path.exists(cand_path):
                                    pvt_path = cand_path
                                    break
                    if os.path.exists(pvt_path):
                        self.load_pvt_file_direct(pvt_path)
                    else:
                        self.output_text.append(f"⚠️ Warning: PVT file not found ({config['pvt_file']})")
            
                if 'elevation_file' in config and config['elevation_file']:
                    elev_path = config['elevation_file']
                    if not os.path.exists(elev_path):
                        if not os.path.isabs(elev_path):
                            elev_path = self.get_repo_path(elev_path)
                        if not os.path.exists(elev_path):
                            # Try to auto-resolve using just the basename in common folders
                            basename = os.path.basename(elev_path)
                            for cand_dir in ['lookup_tables', 'data', 'configs', '']:
                                cand_path = self.get_repo_path(os.path.join(cand_dir, basename))
                                if os.path.exists(cand_path):
                                    elev_path = cand_path
                                    break
                    if os.path.exists(elev_path):
                        self.load_elevation_file_direct(elev_path)
                    else:
                        self.output_text.append(f"⚠️ Warning: Elevation file not found ({config['elevation_file']})")
            
                # Boundary files
                if 'inlet_file' in config and config['inlet_file']:
                    inlet_path = config['inlet_file']
                    if not os.path.exists(inlet_path):
                        if not os.path.isabs(inlet_path):
                            inlet_path = self.get_repo_path(inlet_path)
                        if not os.path.exists(inlet_path):
                            # Try to auto-resolve using just the basename in common folders
                            basename = os.path.basename(inlet_path)
                            for cand_dir in ['lookup_tables', 'data', 'configs', '']:
                                cand_path = self.get_repo_path(os.path.join(cand_dir, basename))
                                if os.path.exists(cand_path):
                                    inlet_path = cand_path
                                    break
                    if os.path.exists(inlet_path):
                        if config.get('inlet_times_hr') is None:
                            self.load_boundary_from_file_direct(inlet_path, self.inlet_table)
                        else:
                            self.inlet_file_path = inlet_path
                    else:
                        self.output_text.append(f"⚠️ Warning: Inlet boundary file not found ({config['inlet_file']})")

                if 'outlet_file' in config and config['outlet_file']:
                    outlet_path = config['outlet_file']
                    if not os.path.exists(outlet_path):
                        if not os.path.isabs(outlet_path):
                            outlet_path = self.get_repo_path(outlet_path)
                        if not os.path.exists(outlet_path):
                            # Try to auto-resolve using just the basename in common folders
                            basename = os.path.basename(outlet_path)
                            for cand_dir in ['lookup_tables', 'data', 'configs', '']:
                                cand_path = self.get_repo_path(os.path.join(cand_dir, basename))
                                if os.path.exists(cand_path):
                                    outlet_path = cand_path
                                    break
                    if os.path.exists(outlet_path):
                        if config.get('outlet_times_hr') is None:
                            self.load_boundary_from_file_direct(outlet_path, self.outlet_table)
                        else:
                            self.outlet_file_path = outlet_path
                    else:
                        self.output_text.append(f"⚠️ Warning: Outlet boundary file not found ({config['outlet_file']})")
            
                # Now populate explicit data if provided
                if 'bc_mode' in config:
                    if config['bc_mode'] == 'multiplier':
                        if config.get('inlet_times_hr') is not None and config.get('inlet_multipliers') is not None:
                            self.populate_boundary_table(self.inlet_table, config['inlet_times_hr'], config['inlet_multipliers'])
                        if config.get('outlet_times_hr') is not None and config.get('outlet_multipliers') is not None:
                            self.populate_boundary_table(self.outlet_table, config['outlet_times_hr'], config['outlet_multipliers'])
                    elif config['bc_mode'] == 'absolute':
                        if config.get('inlet_times_hr') is not None and config.get('inlet_abs_values') is not None:
                            self.populate_boundary_table(self.inlet_table, config['inlet_times_hr'], config['inlet_abs_values'])
                        if config.get('outlet_times_hr') is not None and config.get('outlet_abs_values') is not None:
                            self.populate_boundary_table(self.outlet_table, config['outlet_times_hr'], config['outlet_abs_values'])
            
                # Restore Elevation Table Data (Full state)
                if config.get('elevation_data') is not None:
                    self.set_table_data(self.elevation_table, config['elevation_data'])
            
                # Restore Gas Composition
                if 'gas_composition' in config:
                    self.gas_composition = config['gas_composition']
                    # Update label
                    top_components = sorted(self.gas_composition.items(), key=lambda x: x[1], reverse=True)[:3]
                    comp_str = ", ".join([f"{comp}: {frac:.1%}" for comp, frac in top_components])
                    self.composition_label.setWordWrap(True)
                    self.composition_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                    self.composition_label.setText(f"  ✔  {comp_str} (Imported)")
                    self.composition_label.setStyleSheet("color: #88ccff; font-weight: bold;")
            
                # Restore Matching Tables
                if 'tm_file' in config and config['tm_file']:
                    tm_path = config['tm_file']
                    if not os.path.exists(tm_path):
                        if not os.path.isabs(tm_path):
                            tm_path = self.get_repo_path(tm_path)
                        if not os.path.exists(tm_path):
                            # Try to auto-resolve using just the basename in common folders
                            basename = os.path.basename(tm_path)
                            for cand_dir in ['lookup_tables', 'data', 'configs', '']:
                                cand_path = self.get_repo_path(os.path.join(cand_dir, basename))
                                if os.path.exists(cand_path):
                                    tm_path = cand_path
                                    break
                    if os.path.exists(tm_path):
                        if config.get('tm_full_data') is None:
                            self.load_transient_csv_direct(tm_path)
                        else:
                            self.tm_file_path = tm_path
                    else:
                        self.output_text.append(f"⚠️ Warning: Transient matching file not found ({config['tm_file']})")

                if config.get('ss_matching_data') is not None:
                    self.set_table_data(self.ss_matching_table, config['ss_matching_data'])
                if config.get('tm_full_data') is not None:
                    # Reconstruct FULL internal transient_df for calibration routines
                    try:
                        import pandas as pd
                        data = config['tm_full_data']
                        if data:
                            df = pd.DataFrame(data)
                            # Convert DATE column back to datetime
                            df['DATE'] = pd.to_datetime(df['DATE'])
                            self.transient_df = df
                        
                            self.tm_status_label.setText("Status: Data Loaded  ✔  ")
                            self.tm_status_label.setStyleSheet("color: #00ff00;")
                        
                            # Populate table PREVIEW (head 20)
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
                        
                            # Use first and last dates for summary span
                            start_date = df['DATE'].iloc[0].strftime('%Y-%m-%d %H:%M')
                            end_date = df['DATE'].iloc[-1].strftime('%Y-%m-%d %H:%M')
                            self.tm_data_summary.setText(f"Records: {len(df)} | Span: {start_date} → {end_date}")
                            if hasattr(self, 'validate_transient_csv_df'):
                                self.validate_transient_csv_df(df)
                    except Exception as e:
                        self.output_text.append(f"⚠️ Warning: Could not fully reconstruct Transient DataFrame during import: {e}")
                elif 'tm_matching_data' in config:
                    # Fallback for old config files (preview only)
                    self.set_table_data(self.tm_table, config['tm_matching_data'])
                
                # Restore Transient Matching Specific Settings
                if 'tm_settings' in config:
                    s = config['tm_settings']
                    self.tm_enable_kc_cb.setChecked(s.get('enable_kc', False))
                    self.tm_enable_drift_cb.setChecked(s.get('enable_drift', False))
                    self.tm_val_box.setValue(s.get('kc_value', 1.0))
            
                # Restore Steady State Results
                if 'ss_results' in config and config['ss_results']:
                    res = config['ss_results']
                    self.ss_matching_results = res
                    self.ss_result_roughness.setText(f"Calibrated Roughness: {res['optimal_roughness_mm']:.4f} mm")
                    self.ss_result_error.setText(f"Mean Flow Error: {res['mae_mf']:.3f} kg/s")
                    self.ss_result_roughness.show()
                    self.ss_result_error.show()
                    self.ss_status_label.setText("Calibration Loaded  ✔  ")
                    self.ss_status_label.setStyleSheet("color: #00ff00;")

                # Restore Transient Matching Models and Labels
                if 'tm_models' in config and config['tm_models']:
                    self.tm_models = config['tm_models']
                    self.tm_calibrated_model = self.tm_models.get('calibrated')
                    self.tm_html_path = self.tm_models.get('html_path')
                
                    if self.tm_calibrated_model:
                        if hasattr(self, 'update_tm_result_labels'):
                            self.update_tm_result_labels(self.tm_calibrated_model, imported=True)
                        self.tm_view_plots_btn.setEnabled(True)
                        self.tm_export_btn.setEnabled(True)
                        self.tm_exec_status.setText("Calibration Loaded  ✔  ")
                        self.tm_exec_status.setStyleSheet("color: #00ff00;")
                
                # Reset Results status as simulation needs to be re-run
                self.status_results_row[1].setText("Waiting for simulation...")
                self.status_results_row[2].setText("NO DATA")
                self.status_results_row[2].setStyleSheet("background-color: #555555; color: white; font-weight: bold; padding: 4px; border-radius: 4px;")
            
                self.output_text.append(f"\n✅ Configuration imported from: {os.path.basename(file_path)}\n")
                progress.close()
                QMessageBox.information(self, "Import Successful", f"Configuration loaded from:\n{file_path}")
            
            except Exception as e:
                progress.close()
                error_msg = f"Error importing configuration: {str(e)}"
                self.output_text.append(f"\n❌ {error_msg}\n")
                QMessageBox.critical(self, "Import Error", error_msg)
        
        do_import()

    def export_configuration(self):
        """Export current simulation configuration to JSON file."""
        def do_export():
            try:
                config = self.get_config_dict_for_export()
            
                file_path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Export Configuration",
                    self.get_repo_path("configs") + "/simulation_config.json",
                    "JSON Files (*.json);;All Files (*)"
                )
            
                if not file_path:
                    return
            
                if not file_path.endswith('.json'):
                    file_path += '.json'
                
                progress = WaitDialog("Please wait while exporting configuration...", self)
                progress.setWindowTitle("Exporting Configuration")
                progress.show()
                
                import time
                end_time = time.time() + 0.15
                while time.time() < end_time:
                    QApplication.processEvents()
            
                if 'simulation_start_datetime' in config:
                    config['simulation_start_datetime'] = config['simulation_start_datetime'].isoformat()
            
                with open(file_path, 'w') as f:
                    json.dump(config, f, indent=2, cls=NumpyEncoder)
            
                self.output_text.append(f"\n✅ Configuration exported to: {os.path.basename(file_path)}\n")
                progress.close()
                QMessageBox.information(self, "Export Successful", f"Configuration saved to:\n{file_path}")
            
            except Exception as e:
                if 'progress' in locals():
                    progress.close()
                error_msg = f"Error exporting configuration: {str(e)}"
                self.output_text.append(f"\n❌ {error_msg}\n")
                QMessageBox.critical(self, "Export Error", error_msg)
        
        do_export()

    def get_config_dict(self):
        """Collect all configuration parameters into a dictionary."""



        
        # Validate required files
        if self.pvt_file_path is None:
            raise ValueError("PVT lookup file is required. Please load an NPZ file.")
        
        # Validate elevation data
        x_data, z_data = self.validate_elevation_data()
        
        # If elevation table is populated but no file loaded, save to temp file
        if self.elevation_file_path is None:
            self.elevation_file_path = self.save_elevation_to_temp_csv()
            self.output_text.append("ℹ💡     Using elevation data from table (saved to temporary CSV)\n")
        
        # Calculate pipeline length from elevation data
        pipeline_length = float(np.max(x_data))









        # Read raw GUI values (pressures in barg, temps in °C)
        p_in_barg = float(self.p_inlet_input['spinbox'].value())
        p_out_barg = float(self.p_outlet_input['spinbox'].value())

        # Convert barg -> Pa (absolute). Add standard atmosphere (1.01325 bar) then *1e5
        P_atm_bar = 1.01325
        p_in_pa = (p_in_barg + P_atm_bar) * 1e5
        p_out_pa = (p_out_barg + P_atm_bar) * 1e5

        # Temperatures: input in °C -> convert to K
        T_in_C = float(self.t_inlet_input['spinbox'].value())
        T_out_C = float(self.t_outlet_input['spinbox'].value())
        T_in_K = T_in_C + 273.15
        T_out_K = T_out_C + 273.15

        # HRM Trip Pressure: input in barg -> convert to Pa (absolute)
        hrm_trip_barg = float(self.hrm_trip_pressure_input['spinbox'].value())
        hrm_trip_pa = (hrm_trip_barg + P_atm_bar) * 1e5

        # Calculate t_end from datetime difference with validation
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        end_dt = self.end_datetime.dateTime().toPyDateTime()
        
        # Validate datetime inputs
        if end_dt <= start_dt:
            raise ValueError(
                f"Simulation end time ({end_dt.strftime('%Y-%m-%d %H:%M:%S')}) must be after start time "
                f"({start_dt.strftime('%Y-%m-%d %H:%M:%S')})"
            )
        
        time_delta = end_dt - start_dt
        t_end_seconds = time_delta.total_seconds()
        
        if t_end_seconds <= 0:
            raise ValueError("Simulation duration must be positive")

        # Use correction multiplier from the editable box when enabled (default 1.0)
        kc_multiplier = 1.0
        if getattr(self, 'tm_enable_kc_cb', None) and self.tm_enable_kc_cb.isChecked():
            kc_multiplier = float(self.tm_val_box.value())

        drift_info = None
        if getattr(self, 'tm_enable_drift_cb', None) and self.tm_enable_drift_cb.isChecked() and getattr(self, 'tm_calibrated_model', None):
            drift_info = {
                'enabled': True,
                'value': float(self.tm_calibrated_model.get('eps_inlet_kg_per_s', 0.0)),
                'policy': 'inlet',
            }

        config = {
            # Pipeline (length now calculated from elevation data)
            'length': pipeline_length,
            'diameter': self.diameter_input['spinbox'].value(),
            'roughness': self.roughness_input['spinbox'].value() / 1000,
            'elevation_change': float(z_data[-1] - z_data[0]),  # Calculated from data
            'n_nodes': self.nodes_input['spinbox'].value(),

            # NEW: File paths
            'pvt_file': self.pvt_file_path,
            'elevation_file': self.elevation_file_path,

            # Fluid (from loaded NPZ metadata)
            'fluid_name': self.loaded_mixture_name or self.loaded_fluid_name or "Unknown",

            # Operating (converted)
            'mass_flow': self.mass_flow_input['spinbox'].value(),
            'p_inlet': p_in_pa,    # Pa (absolute)
            'p_outlet': p_out_pa,  # Pa (absolute)
            'T_inlet': T_in_K,     # K
            'T_outlet': T_out_K,   # K
            'hrm_trip_pressure': hrm_trip_pa,  # Pa (absolute)

            # Simulation - calculated from datetime
            't_end': t_end_seconds,
            'simulation_start_datetime': start_dt,  # Store for plotting
            'method': self.get_solver_method() if hasattr(self, 'get_solver_method') else 'RK45',
            'thermal_mode': self.get_thermal_mode() if hasattr(self, 'get_thermal_mode') else 'pchip_instant',
            'rtol': self.rtol_input.value(),
            'atol': self.atol_input.value(),
            'max_step': self.max_step_input['spinbox'].value(),
            'kc_multiplier': kc_multiplier,
            'use_lookup_table': False,  # Always False with NPZ
            'use_lru_cache': self.use_cache_check.isChecked(),
            'lookup_table_points': 2000,  # Fixed default
            'kc_model': None,
            'drift_info': drift_info,
        }

        # Temperature boundary conditions
        if hasattr(self, 'get_thermal_bc_settings'):
            thermal_bc = self.get_thermal_bc_settings(relative_paths=False)
            t_mode = thermal_bc['mode']
            if t_mode == 'diurnal':
                d_cfg = thermal_bc['diurnal']
                if d_cfg['T_in_min_C'] >= d_cfg['T_in_max_C']:
                    raise ValueError("Diurnal KBA T_in_min must be strictly less than T_in_max.")
                if d_cfg['T_out_min_C'] >= d_cfg['T_out_max_C']:
                    raise ValueError("Diurnal HRM T_out_min must be strictly less than T_out_max.")
            elif t_mode == 'csv_lookahead':
                if getattr(self, 'thermal_scada_df', None) is None:
                    raise ValueError(
                        "CSV Look-Ahead Split mode requires a loaded historical SCADA CSV "
                        "(e.g., data/TRANSIENT.csv)."
                    )
                thermal_bc['scada_df'] = self.thermal_scada_df
            config['thermal_bc'] = thermal_bc
        else:
            config['thermal_bc'] = {'mode': 'constant'}

        # Boundary conditions
        bc_mode_index = self.bc_mode_combo.currentIndex()

        if bc_mode_index == 0:  # Auto
            config['bc_mode'] = 'auto'

        elif bc_mode_index == 1:  # Multiplier
            config['bc_mode'] = 'multiplier'
            # Use validate_boundary_table to get times in hours
            inlet_times_hr, inlet_values, inlet_trans_hr = self.validate_boundary_table(self.inlet_table, "Inlet")
            config['inlet_times_hr'] = inlet_times_hr
            config['inlet_multipliers'] = inlet_values
            
            if inlet_trans_hr is not None:
                config['inlet_transition'] = inlet_trans_hr * 3600.0
            else:
                # Convert transition time from hours to seconds
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0

            outlet_times_hr, outlet_values, outlet_trans_hr = self.validate_boundary_table(self.outlet_table, "Outlet")
            config['outlet_times_hr'] = outlet_times_hr
            config['outlet_multipliers'] = outlet_values
            
            if outlet_trans_hr is not None:
                config['outlet_transition'] = outlet_trans_hr * 3600.0
            else:
                # Convert transition time from hours to seconds
                config['outlet_transition'] = self.outlet_transition_input['spinbox'].value() * 3600.0

        else:  # Absolute
            config['bc_mode'] = 'absolute'
            # Use validate_boundary_table to get times in hours
            inlet_times_hr, inlet_values, inlet_trans_hr = self.validate_boundary_table(self.inlet_table, "Inlet")
            config['inlet_times_hr'] = inlet_times_hr
            config['inlet_abs_values'] = inlet_values
            
            if inlet_trans_hr is not None:
                config['inlet_transition'] = inlet_trans_hr * 3600.0
            else:
                # Convert transition time from hours to seconds
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0

            outlet_times_hr, outlet_values, outlet_trans_hr = self.validate_boundary_table(self.outlet_table, "Outlet")
            config['outlet_times_hr'] = outlet_times_hr
            config['outlet_abs_values'] = outlet_values
            
            if outlet_trans_hr is not None:
                config['outlet_transition'] = outlet_trans_hr * 3600.0
            else:
                # Convert transition time from hours to seconds
                config['outlet_transition'] = self.outlet_transition_input['spinbox'].value() * 3600.0

        return config

    def run_simulation(self):
        """Execute the simulation in a worker thread."""
        try:
            # Clear output
            self.output_text.clear()
            self.output_text.append(f" STARTING SIMULATION ".center(80, '━') + "\n")
            
            # Reset Results status
            self.status_results_row[1].setText("Simulation running...")
            self.status_results_row[2].setText("WAIT")
            self.status_results_row[2].setStyleSheet("background-color: #ffaa00; color: black; font-weight: bold; padding: 4px; border-radius: 4px;")
            
            # Validate datetime inputs first
            try:
                start_dt = self.start_datetime.dateTime().toPyDateTime()
                end_dt = self.end_datetime.dateTime().toPyDateTime()
                
                if end_dt <= start_dt:
                    error_msg = (
                        f"❌ ERROR: Invalid simulation time range\n"
                        f"   Start: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"   End:   {end_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"   End time must be after start time!\n"
                    )
                    self.output_text.append(error_msg)
                    QMessageBox.critical(self, "Validation Error", 
                                        f"Invalid simulation time range.\n\n"
                                        f"Start: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
                                        f"End: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                                        f"End time must be after start time!")
                    return
                
                # Show simulation period
                duration_hours = (end_dt - start_dt).total_seconds() / 3600.0
                self.output_text.append(f"Simulation Period:\n")
                self.output_text.append(f"  Start: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.output_text.append(f"  End:   {end_dt.strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.output_text.append(f"  Duration: {duration_hours:.2f} hours\n\n")
                
            except Exception as e:
                error_msg = f"❌ ERROR: Invalid datetime input - {str(e)}\n"
                self.output_text.append(error_msg)
                QMessageBox.critical(self, "Validation Error", 
                                    f"Invalid datetime input:\n\n{str(e)}")
                return
            
            # Disable run button
            self.run_button.setEnabled(False)
            self.run_button.setText("⏳ Running...")
            
            # Get configuration (this will also validate boundary conditions)
            try:
                config = self.get_config_dict()
            except ValueError as e:
                error_msg = f"❌ ERROR: Configuration validation failed\n{str(e)}\n"
                self.output_text.append(error_msg)
                QMessageBox.critical(self, "Validation Error", 
                                    f"Configuration validation failed:\n\n{str(e)}")
                self.run_button.setEnabled(True)
                self.run_button.setText("▶ Run Simulation")
                return
            
            # Display configuration summary

            self.output_text.append("Configuration Summary:")
            self.output_text.append(f"  Pipeline: {config['length']/1000:.1f} km, {config['diameter']*1000:.0f} mm diameter")
            self.output_text.append(f"  Nodes: {config['n_nodes']}")


            self.output_text.append(f"  Fluid: {config['fluid_name']}")

            # Show the original user-friendly values (barg and °C)
            p_in_barg_display = config['p_inlet']/1e5 - 1.01325
            p_out_barg_display = config['p_outlet']/1e5 - 1.01325
            t_in_C_display = config['T_inlet'] - 273.15
            t_out_C_display = config['T_outlet'] - 273.15

            self.output_text.append(f"  Initial Pressures (user input): {p_in_barg_display:.2f} barg (In) -> {p_out_barg_display:.2f} barg (Out)")
            self.output_text.append(f"  Initial Temps (user input): {t_in_C_display:.2f} °C (In) -> {t_out_C_display:.2f} °C (Out)")


            self.output_text.append(f"  Simulation time: {config['t_end']/3600:.1f} hours")
            self.output_text.append(f"  Solver: {config.get('method', 'RK45')} | Spatial Thermal: {config.get('thermal_mode', 'pchip_instant')}")
            self.output_text.append(f"  BC Mode: {config['bc_mode']} | Thermal BC: {config.get('thermal_bc', {}).get('mode', 'constant')}\n")
            
            # Create and start worker thread
            self.simulation_thread = SimulationThread(config)
            self.simulation_thread.finished.connect(self.on_simulation_finished)
            self.simulation_thread.error.connect(self.on_simulation_error)
            self.simulation_thread.log.connect(self.on_simulation_log)
            self.simulation_thread.start()
            
        except Exception as e:
            self.on_simulation_error(f"Configuration Error: {str(e)}")

    def on_simulation_log(self, log_text):
        """Handle log messages from simulation thread."""
        self.output_text.append(log_text)
        # Auto-scroll to bottom
        scrollbar = self.output_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def on_simulation_finished(self, results):
        """Handle successful simulation completion."""
        self.results = results
        
        self.output_text.append("\n" + f" SIMULATION COMPLETED SUCCESSFULLY ".center(80, '━') + "\n")
        
        # Display summary statistics
        self.display_results_summary(results)
        
        # Update results status
        self.status_results_row[1].setText("Results ready for viewing")
        self.status_results_row[2].setText("READY")
        self.status_results_row[2].setStyleSheet("background-color: #00ff00; color: black; font-weight: bold; padding: 4px; border-radius: 4px;")
        
        # Re-enable buttons
        self.run_button.setEnabled(True)
        self.run_button.setText("▶ Run Simulation")
        
        # Enable Results tab plot viewers
        self.view_selected_btn.setEnabled(True)
        self.view_all_btn.setEnabled(True)
        
        # Enable Export tab
        self.export_selected_btn.setEnabled(True)
        
        self.output_text.append("\n✅ Results available - use Results tab to view individual plots")

    def on_simulation_error(self, error_msg):
        """Handle simulation errors."""
        self.output_text.append("\n" + f" ❌ SIMULATION ERROR ".center(80, '━') + "\n")
        self.output_text.append(error_msg)
        
        # Re-enable run button
        self.run_button.setEnabled(True)
        self.run_button.setText("▶ Run Simulation")
        
        # Show error dialog
        QMessageBox.critical(self, "Simulation Error", 
                           "An error occurred during simulation. See output for details.")

    def display_results_summary(self, results):
        """Display summary statistics from results."""
        psol = results['pressures']
        msol = results['mass_flows']
        pack = results['line_pack']
        conservation = results['conservation']
        
        self.output_text.append("\n" + f" RESULTS SUMMARY ".center(80, '━'))
        
        self.output_text.append(f"\nPressure Statistics:")
        self.output_text.append(f"  Min: {np.min(psol)/1e5 - 1.01325:.2f} barg")
        self.output_text.append(f"  Max: {np.max(psol)/1e5 - 1.01325:.2f} barg")
        self.output_text.append(f"  Range: {(np.max(psol)-np.min(psol))/1e5:.2f} bar")
        
        self.output_text.append(f"\nMass Flow Statistics:")
        self.output_text.append(f"  Min: {np.min(msol)*3600:.2f} kg/h")
        self.output_text.append(f"  Max: {np.max(msol)*3600:.2f} kg/h")
        self.output_text.append(f"  Range: {(np.max(msol)-np.min(msol))*3600:.2f} kg/h")
        
        self.output_text.append(f"\nLine Pack Analysis:")
        self.output_text.append(f"  Initial: {pack[0]/1000:.2f} tonnes")
        self.output_text.append(f"  Final: {pack[-1]/1000:.2f} tonnes")
        self.output_text.append(f"  Change: {(pack[-1]-pack[0])/1000:.2f} tonnes ({(pack[-1]-pack[0])/pack[0]*100:.1f}%)")
        
        self.output_text.append(f"\nMass Conservation:")
        self.output_text.append(f"  Mean absolute error: {conservation['mean_abs_error']:.4f} kg/s")
        self.output_text.append(f"  Max absolute error: {conservation['max_abs_error']:.4f} kg/s")
        
        self.output_text.append(f"\nPerformance:")
        self.output_text.append(f"  Execution time: {results['execution_time']:.2f} seconds")
        self.output_text.append(f"  Time steps: {results['n_steps']}")
        self.output_text.append(f"  Average step size: {results['times'][-1]/results['n_steps']:.2f} seconds")

    def generate_plots(self):
        """Generate all visualization plots."""
        if self.results is None:
            QMessageBox.warning(self, "No Results", 
                            "Please run a simulation first before generating plots.")
            return

        try:
            self.output_text.append("\n" + f" GENERATING PLOTS ".center(80, '━') + "\n")

            # The plotting module expects a single 'results' dict which contains
            # the pipeline config under results['config']['pipeline'].
            # Call generate_all_plots with the results dict only.
            ISG.generate_all_plots(self.results)

            self.output_text.append("✅ All plots generated successfully")

        except Exception as e:
            # Show short message in output and a dialog for visibility
            error_msg = f"Error generating plots: {type(e).__name__}: {str(e)}"
            self.output_text.append(f"❌ {error_msg}")
            QMessageBox.critical(self, "Plot Generation Error", error_msg)

    def generate_pvt_lookup(self):
        """Generate PVT lookup table and plots for multi-component mixture"""
        try:
            # Check if composition is defined
            if not self.gas_composition:
                QMessageBox.warning(self, "No Composition", 
                                  "Please define gas composition first")
                return
            
            # Get parameters
            p_min = float(self.pvt_p_min.text()) * 1e5  # Convert bar to Pa
            p_max = float(self.pvt_p_max.text()) * 1e5
            nP = int(self.pvt_p_points.text())
            T_min = float(self.pvt_t_min.text())
            T_max = float(self.pvt_t_max.text())
            nT = int(self.pvt_t_points.text())
            
            # Validate inputs
            if p_min >= p_max or T_min >= T_max:
                QMessageBox.warning(self, "Invalid Range", 
                                  "Min values must be less than max values")
                return
            
            if nP < 10 or nT < 10:
                QMessageBox.warning(self, "Invalid Grid Size", 
                                  "Grid size must be at least 10 points")
                return
            
            # Normalize composition
            normalized_comp, original_sum = normalize_composition(self.gas_composition)
            
            # Create composition summary for display
            top_comps = sorted(normalized_comp.items(), key=lambda x: x[1], reverse=True)[:3]
            comp_summary = ", ".join([f"{c}: {f:.1%}" for c, f in top_comps])
            
            # Confirm generation
            reply = QMessageBox.question(
                self, "Generate PVT Lookup",
                f"Generate PVT lookup table for multi-component mixture?\n\n"
                f"Composition: {comp_summary}\n"
                f"Pressure: {p_min/1e5:.1f}-{p_max/1e5:.1f} bar ({nP} points)\n"
                f"Temperature: {T_min:.1f}-{T_max:.1f} K ({nT} points)\n\n"
                f"This will create NPZ file and HTML plots in lookup_tables/\n"
                f"Generation may take 30-60 seconds.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply != QMessageBox.StandardButton.Yes:
                return
            
            self.output_text.append("\n" + "="*80)
            self.output_text.append("GENERATING MULTI-COMPONENT PVT LOOKUP TABLE")
            self.output_text.append("="*80)
            self.output_text.append(f"Original sum: {original_sum:.6f}")
            self.output_text.append(f"Normalized composition: {comp_summary}")
            self.output_text.append(f"Pressure range: {p_min/1e5:.1f} - {p_max/1e5:.1f} bar")
            self.output_text.append(f"Temperature range: {T_min:.1f} - {T_max:.1f} K")
            self.output_text.append(f"Grid: {nP} × {nT} points\n")
            
            # Disable button during generation
            self.pvt_generate_btn.setEnabled(False)
            self.pvt_generate_btn.setText("⏳ Generating...")
            
            # Import multi-component PVT_lookup
            import engine.PVT_lookup_multicomponent as PVT_multi
            
            # Create configuration with normalized composition
            config = PVT_multi.LookupTableConfig(
                composition=normalized_comp,
                p_min=p_min,
                p_max=p_max,
                T_min=T_min,
                T_max=T_max,
                nP=nP,
                nT=nT,
                output_dir="lookup_tables"
            )
            
            # Start generation in background thread
            self.pvt_thread = PVTGenerationThreadMulti(config)
            self.pvt_thread.progress.connect(self.on_pvt_progress)
            self.pvt_thread.finished.connect(self.on_pvt_finished)
            self.pvt_thread.error.connect(self.on_pvt_error)
            self.pvt_thread.start()
            
        except Exception as e:
            self.output_text.append(f"\n❌ Error starting PVT generation: {str(e)}\n")
            QMessageBox.critical(self, "Generation Error",
                               f"Failed to start PVT generation:\n\n{str(e)}")
            self.pvt_generate_btn.setEnabled(True)
            self.pvt_generate_btn.setText("⚙️  Generate PVT Gas Properties")

    def on_pvt_progress(self, message):
        """Handle progress messages from PVT generation thread."""
        self.output_text.append(message)

    def on_pvt_finished(self, output_file, validation_stats):
        """Handle successful completion of PVT generation."""
        self.output_text.append(f"\nAll files saved in: lookup_tables/")
        self.output_text.append("="*80 + "\n")
        
        # Update PVT file path and enable viewer
        self.pvt_file_path = output_file
        self.pvt_plot_dir = Path("lookup_tables")
        self.pvt_view_btn.setEnabled(True)
        output_filename = Path(output_file).name
        self.pvt_file_label.setText(f"  ✔  {output_filename}")
        self.pvt_file_label.setStyleSheet("color: #00ff00; font-weight: bold;")
        
        # Extract fluid/mixture names from the generated NPZ metadata
        try:
            data = np.load(output_file, allow_pickle=True)
            if 'metadata' in data:
                import json
                metadata = json.loads(str(data['metadata']))
                self.loaded_fluid_name = metadata.get('fluid_name', 'Unknown')
                self.loaded_mixture_name = metadata.get('mixture_name', None)
        except Exception as e:
            self.output_text.append(f"⚠ Warning: Could not read metadata from NPZ: {str(e)}")
        
        # Re-enable button
        self.pvt_generate_btn.setEnabled(True)
        self.pvt_generate_btn.setText("⚙️  Generate PVT Gas Properties")
        
        QMessageBox.information(
            self, "PVT Generation Complete",
            f"Successfully generated PVT lookup table!\n\n"
            f"NPZ file: {output_filename}\n"
            f"Location: lookup_tables/\n\n"
            f"Success rate: {validation_stats['success_rate']:.1f}%\n"
            f"Computation time: {validation_stats['computation_time_sec']:.1f}s\n\n"
            f"You can now load this file or view the plots."
        )

    def on_pvt_error(self, error_message):
        """Handle errors from PVT generation thread."""
        self.output_text.append(f"\n❌ Error generating PVT lookup: {error_message}\n")
        QMessageBox.critical(self, "Generation Error",
                           f"Failed to generate PVT lookup:\n\n{error_message}")
        
        # Re-enable button
        self.pvt_generate_btn.setEnabled(True)
        self.pvt_generate_btn.setText("⚙️ Generate PVT Lookup & Plots")

    def view_pvt_plot(self):
        """View selected PVT property plot in web browser."""
        if self.pvt_plot_dir is None:
            QMessageBox.warning(self, "No Plots Available", 
                              "Please load a PVT NPZ file first to detect plot directory.")
            return
        
        # Get the fluid/mixture identifier from loaded NPZ
        fluid_identifier = self.loaded_mixture_name or self.loaded_fluid_name
        if not fluid_identifier:
            QMessageBox.warning(self, "No Fluid Identified", 
                              "Could not determine fluid name from loaded NPZ file.")
            return
        
        # Map combo box selection to plot property name
        property_mapping = {
            "Density (3D Surface)": "density",
            "Density (Contour)": "density_contour",
            "Viscosity (3D Surface)": "viscosity",
            "Viscosity (Contour)": "viscosity_contour",
            "drho/dP (3D Surface)": "drho_dp",
            "drho/dP (Contour)": "drho_dp_contour",
            "Compressibility Factor (3D Surface)": "compressibility_factor",
            "Compressibility Factor (Contour)": "compressibility_factor_contour"
        }
        
        selected_plot = self.pvt_plot_combo.currentText()
        property_name = property_mapping.get(selected_plot)
        
        if not property_name:
            QMessageBox.warning(self, "Invalid Selection", 
                              f"Unknown plot type: {selected_plot}")
            return
        
        # Construct exact filename using the loaded fluid identifier
        plot_filename = f"{property_name}_{fluid_identifier}.html"
        plot_file = self.pvt_plot_dir / plot_filename
        
        if not plot_file.exists():
            QMessageBox.warning(self, "Plot Not Found", 
                              f"Plot file not found: {plot_filename}\n\n"
                              f"Generate PVT plots using the 'Generate PVT' button.")
            return
        try:
            webbrowser.open(f'file://{plot_file.absolute()}')
            self.output_text.append(f"✅ Opened PVT plot: {plot_file.name}")
        except Exception as e:
            QMessageBox.critical(self, "Error Opening Plot", 
                               f"Failed to open plot in browser:\n{str(e)}")

    def view_selected_plots(self):
        """View selected plots from Results tab."""
        if self.results is None:
            QMessageBox.warning(self, "No Results", 
                              "Please run a simulation first.")
            return
        
        # Get selected plot types
        selected_plots = []
        for key, checkbox in self.plot_checkboxes.items():
            if checkbox.isChecked():
                selected_plots.append(key)
        
        if not selected_plots:
            QMessageBox.information(self, "No Plots Selected", 
                                   "Please select at least one plot type to view.")
            return
        
        try:
            self.output_text.append("\n" + "="*80)
            self.output_text.append("GENERATING SELECTED PLOTS")
            self.output_text.append("="*80)
            
            pipeline_config = self.results['config']['pipeline']
            
            # Generate each selected plot
            for plot_key in selected_plots:
                if plot_key == "pressure_profiles":
                    ISG.plot_pressure_profiles(self.results, pipeline_config)
                    self.output_text.append("✅ Pressure Profiles")
                    
                elif plot_key == "pressure_time_series":
                    ISG.plot_pressure_time_series(self.results, pipeline_config)
                    self.output_text.append("✅ Pressure Time Series")
                
                elif plot_key == "pressure_time_series_interactive":
                    ISG.plot_pressure_time_series_interactive_simple(self.results, pipeline_config)
                    self.output_text.append("✅ Interactive Pressure Time Series (Button Mode)")
                
                elif plot_key == "pressure_heatmap":
                    ISG.plot_pressure_heatmap(self.results, pipeline_config)
                    self.output_text.append("✅ Pressure Heatmap (2D)")
                
                elif plot_key == "mass_flow_profiles":
                    ISG.plot_mass_flow_profiles(self.results, pipeline_config)
                    self.output_text.append("✅ Mass Flow Profiles")
                
                elif plot_key == "temperature_profile":
                    ISG.plot_temperature_profile(self.results, pipeline_config)
                    self.output_text.append("✅ Temperature Profile")
                
                elif plot_key == "density_profiles":
                    ISG.plot_density_profiles(self.results, pipeline_config)
                    self.output_text.append("✅ Density Profiles")
                
                elif plot_key == "viscosity_profiles":
                    ISG.plot_viscosity_profiles(self.results, pipeline_config)
                    self.output_text.append("✅ Viscosity Profiles")
                    
                elif plot_key == "boundary_flows":
                    ISG.plot_boundary_flows(self.results)
                    self.output_text.append("✅ Boundary Mass Flows")
                
                elif plot_key == "boundary_temps":
                    ISG.plot_boundary_temps(self.results)
                    self.output_text.append("✅ Boundary Temperatures")
                    
                elif plot_key == "mass_flow_heatmap":
                    ISG.plot_mass_flow_heatmap(self.results, pipeline_config)
                    self.output_text.append("✅ Mass Flow Heatmap")
                    
                elif plot_key == "line_pack":
                    ISG.plot_line_pack(self.results)
                    self.output_text.append("✅ Line Pack Evolution")
                
                elif plot_key == "elevation_profile":
                    ISG.plot_elevation_profile(self.results, pipeline_config)
                    self.output_text.append("✅ Pipeline Elevation Profile")
                    
                elif plot_key == "mass_conservation":
                    ISG.plot_mass_conservation(self.results)
                    self.output_text.append("✅ Mass Conservation Analysis")
            
            # Show all plots
            plt.show()
            self.output_text.append(f"\n✅ Generated {len(selected_plots)} plot(s)")
            
        except Exception as e:
            error_msg = f"Error generating plots: {type(e).__name__}: {str(e)}"
            self.output_text.append(f"❌ {error_msg}")
            QMessageBox.critical(self, "Plot Generation Error", error_msg)

    def view_all_plots(self):
        """View all available plots together."""
        if self.results is None:
            QMessageBox.warning(self, "No Results", 
                              "Please run a simulation first.")
            return
        
        try:
            self.output_text.append("\n" + "="*80)
            self.output_text.append("GENERATING ALL PLOTS")
            self.output_text.append("="*80 + "\n")
            
            # Use the built-in generate_all_plots function
            ISG.generate_all_plots(self.results)
            
            self.output_text.append("✅ All plots generated successfully")
            
        except Exception as e:
            error_msg = f"Error generating plots: {type(e).__name__}: {str(e)}"
            self.output_text.append(f"❌ {error_msg}")
            QMessageBox.critical(self, "Plot Generation Error", error_msg)

    def get_config_dict_for_export(self):
        """Get configuration dictionary suitable for export (without validation)."""
        p_in_barg = float(self.p_inlet_input['spinbox'].value())
        p_out_barg = float(self.p_outlet_input['spinbox'].value())
        
        P_atm_bar = 1.01325
        p_in_pa = (p_in_barg + P_atm_bar) * 1e5
        p_out_pa = (p_out_barg + P_atm_bar) * 1e5
        
        T_in_C = float(self.t_inlet_input['spinbox'].value())
        T_out_C = float(self.t_outlet_input['spinbox'].value())
        T_in_K = T_in_C + 273.15
        T_out_K = T_out_C + 273.15

        start_dt = self.start_datetime.dateTime().toPyDateTime()
        end_dt = self.end_datetime.dateTime().toPyDateTime()
        time_delta = end_dt - start_dt
        t_end_seconds = time_delta.total_seconds()

        # Use correction multiplier from the editable box when enabled (default 1.0)
        kc_multiplier = 1.0
        if getattr(self, 'tm_enable_kc_cb', None) and self.tm_enable_kc_cb.isChecked():
            kc_multiplier = float(self.tm_val_box.value())

        drift_info = None
        if getattr(self, 'tm_enable_drift_cb', None) and self.tm_enable_drift_cb.isChecked() and getattr(self, 'tm_calibrated_model', None):
            drift_info = {
                'enabled': True,
                'value': float(self.tm_calibrated_model.get('eps_inlet_kg_per_s', 0.0)),
                'policy': 'inlet',
            }

        paths_only = getattr(self, 'export_paths_only_cb', None) and self.export_paths_only_cb.isChecked()
        trip_barg = float(self.hrm_trip_pressure_input['spinbox'].value())

        config = {
            'diameter': self.diameter_input['spinbox'].value(),
            'roughness': self.roughness_input['spinbox'].value() / 1000,
            'n_nodes': self.nodes_input['spinbox'].value(),
            'pvt_file': self.get_relative_path(self.pvt_file_path),
            'elevation_file': self.get_relative_path(self.elevation_file_path),
            'elevation_data': None if (paths_only and self.elevation_file_path) else self.get_table_data(self.elevation_table),
            'fluid_name': self.loaded_mixture_name or self.loaded_fluid_name or "Unknown",
            'mass_flow': self.mass_flow_input['spinbox'].value(),
            'p_inlet': p_in_pa,
            'p_outlet': p_out_pa,
            'T_inlet': T_in_K,
            'T_outlet': T_out_K,
            'outlet_trip_pressure_barg': trip_barg,
            'hrm_trip_pressure_barg': trip_barg,
            't_end': t_end_seconds,
            'simulation_start_datetime': start_dt,
            'method': self.get_solver_method() if hasattr(self, 'get_solver_method') else 'RK45',
            'thermal_mode': self.get_thermal_mode() if hasattr(self, 'get_thermal_mode') else 'pchip_instant',
            'rtol': self.rtol_input.value(),
            'atol': self.atol_input.value(),
            'max_step': self.max_step_input['spinbox'].value(),
            'kc_multiplier': kc_multiplier,
            'kc_model': None,
            'drift_info': drift_info,
            'use_lru_cache': self.use_cache_check.isChecked(),
            'thermal_bc': self.get_thermal_bc_settings(relative_paths=True) if hasattr(self, 'get_thermal_bc_settings') else {'mode': 'constant'},
            'gas_composition': self.gas_composition,
            'inlet_file': self.get_relative_path(getattr(self, 'inlet_file_path', None)),
            'outlet_file': self.get_relative_path(getattr(self, 'outlet_file_path', None)),
            'ss_file': self.get_relative_path(getattr(self, 'ss_file_path', None)),
            'tm_file': self.get_relative_path(getattr(self, 'tm_file_path', None)),
            'ss_matching_data': None if (paths_only and getattr(self, 'ss_file_path', None)) else self.get_table_data(self.ss_matching_table),
            'tm_full_data': None if (paths_only and getattr(self, 'tm_file_path', None)) else (self.transient_df.to_dict(orient='records') if self.transient_df is not None else None),
            'tm_settings': {
                'enable_kc': self.tm_enable_kc_cb.isChecked(),
                'enable_drift': self.tm_enable_drift_cb.isChecked(),
                'kc_value': float(self.tm_val_box.value())
            },
            'ss_results': getattr(self, 'ss_matching_results', None),
            'tm_models': getattr(self, 'tm_models', None)
        }
        
        bc_mode_index = self.bc_mode_combo.currentIndex()
        
        if bc_mode_index == 0:
            config['bc_mode'] = 'auto'
        elif bc_mode_index == 1:
            config['bc_mode'] = 'multiplier'
            try:
                inlet_times_hr, inlet_values = self.read_boundary_table(self.inlet_table)
                config['inlet_times_hr'] = None if (paths_only and getattr(self, 'inlet_file_path', None)) else inlet_times_hr
                config['inlet_multipliers'] = None if (paths_only and getattr(self, 'inlet_file_path', None)) else inlet_values
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0
                
                outlet_times_hr, outlet_values = self.read_boundary_table(self.outlet_table)
                config['outlet_times_hr'] = None if (paths_only and getattr(self, 'outlet_file_path', None)) else outlet_times_hr
                config['outlet_multipliers'] = None if (paths_only and getattr(self, 'outlet_file_path', None)) else outlet_values
                config['outlet_transition'] = self.outlet_transition_input['spinbox'].value() * 3600.0
            except:
                pass
        else:
            config['bc_mode'] = 'absolute'
            try:
                inlet_times_hr, inlet_values = self.read_boundary_table(self.inlet_table)
                config['inlet_times_hr'] = None if (paths_only and getattr(self, 'inlet_file_path', None)) else inlet_times_hr
                config['inlet_abs_values'] = None if (paths_only and getattr(self, 'inlet_file_path', None)) else inlet_values
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0
                
                outlet_times_hr, outlet_values = self.read_boundary_table(self.outlet_table)
                config['outlet_times_hr'] = None if (paths_only and getattr(self, 'outlet_file_path', None)) else outlet_times_hr
                config['outlet_abs_values'] = None if (paths_only and getattr(self, 'outlet_file_path', None)) else outlet_values
                config['outlet_transition'] = self.outlet_transition_input['spinbox'].value() * 3600.0
            except:
                pass
        
        return config

    def get_table_data(self, table):
        """Extract all data from a QTableWidget into a list of lists."""
        data = []
        for r in range(table.rowCount()):
            row_data = []
            for c in range(table.columnCount()):
                item = table.item(r, c)
                row_data.append(item.text() if item else "")
            data.append(row_data)
        return data

    def set_table_data(self, table, data):
        """Populate a QTableWidget with data from a list of lists."""
        table.setRowCount(len(data))
        for r, row_values in enumerate(data):
            for c, val in enumerate(row_values):
                table.setItem(r, c, QTableWidgetItem(str(val)))

    def populate_boundary_table(self, table, times_hr, values):
        """Populate a boundary condition table with time and value data."""
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        table.setRowCount(len(times_hr))
        
        for i, (t_hr, val) in enumerate(zip(times_hr, values)):
            dt = start_dt + timedelta(hours=float(t_hr))
            qdt = QDateTime.fromSecsSinceEpoch(int(dt.timestamp()), Qt.TimeSpec.LocalTime)
            self.set_datetime_cell(table, i, 0, qdt)
            table.setItem(i, 1, QTableWidgetItem(str(val)))

    def read_boundary_table(self, table):
        """Read times and values from boundary condition table without validation."""
        start_dt = self.start_datetime.dateTime().toPyDateTime()
        times_hr = []
        values = []
        
        for row in range(table.rowCount()):
            datetime_widget = table.cellWidget(row, 0)
            if datetime_widget:
                qdt = datetime_widget.dateTime()
                dt = qdt.toPyDateTime()
                hours_elapsed = (dt - start_dt).total_seconds() / 3600.0
                times_hr.append(hours_elapsed)
            
            value_item = table.item(row, 1)
            if value_item:
                values.append(float(value_item.text()))
        
        return times_hr, values

    def load_pvt_file_direct(self, file_path):
        """Load PVT file directly (used by import_configuration)."""
        try:
            import json
            data = np.load(file_path, allow_pickle=True)
            metadata = json.loads(str(data['metadata']))
            
            self.pvt_file_path = file_path
            self.loaded_fluid_name = metadata.get('fluid_name')
            self.loaded_mixture_name = metadata.get('mixture_name')
            
            fluid_display = self.loaded_mixture_name or self.loaded_fluid_name
            self.pvt_file_label.setWordWrap(True)
            self.pvt_file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.pvt_file_label.setText(f"  ✔  {os.path.basename(file_path)}")
            self.pvt_file_label.setToolTip(f"{file_path}\nFluid: {fluid_display}")
            self.pvt_file_label.setStyleSheet("color: #00ff00; font-style: normal;")
            if hasattr(self, 'output_text'):
                self.output_text.append(f"✅ Imported fluid properties from {os.path.basename(file_path)}\n")
            
            # Enable PVT plot viewer and detect plot directory
            from pathlib import Path
            parent_dir = Path(file_path).parent
            self.pvt_plot_dir = parent_dir
            
            # Check if HTML plots exist in the same directory
            html_files = list(parent_dir.glob("*.html"))
            if html_files:
                self.pvt_view_btn.setEnabled(True)
                if hasattr(self, 'output_text'):
                    self.output_text.append(f"  Found {len(html_files)} HTML plot(s) in directory")
            else:
                if hasattr(self, 'output_text'):
                    self.output_text.append("  Note: No HTML plots found. Generate them with PVT_lookup.py")
                    
        except Exception as e:
            raise Exception(f"Failed to load PVT file: {str(e)}")

    def load_elevation_file_direct(self, file_path):
        """Load elevation file directly (used by import_configuration)."""
        try:
            df = pd.read_csv(file_path)
            if 'x' not in df.columns or 'z' not in df.columns:
                raise ValueError("CSV must contain 'x' and 'z' columns")
            
            self.elevation_file_path = file_path
            self.elevation_file_label.setText(f"  ✔  {os.path.basename(file_path)}")
            self.elevation_file_label.setStyleSheet("color: #00ff00; font-style: normal;")
            
            self.elevation_table.setRowCount(len(df))
            for i, row in df.iterrows():
                self.elevation_table.setItem(i, 0, QTableWidgetItem(str(row['x'])))
                self.elevation_table.setItem(i, 1, QTableWidgetItem(str(row['z'])))
            
            if hasattr(self, 'output_text'):
                self.output_text.append(f"✅ Imported {len(df)} rows into Elevation table from {os.path.basename(file_path)}\n")
        except Exception as e:
            raise Exception(f"Failed to load elevation file: {str(e)}")

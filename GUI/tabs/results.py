# ==============================================================================
# RESULTS TAB MIXIN
# ------------------------------------------------------------------------------
# Offers a centralized dashboard for selecting which visualization plots 
# (e.g. Plotly HTML files) to open after a successful simulation. Provides 
# a granular checklist of mass flows, pressures, temperatures, and HRM trip events.
# ==============================================================================

from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import os
import pandas as pd
import numpy as np

class ResultsTabMixin:
    """
    A GUI mixin class providing layout and event logic for viewing post-simulation plots.
    """
    
    def create_results_tab(self):
        """Create results tab with modular plot selection."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)  # Add margins
        layout.setSpacing(15)  # Add spacing between groups
        
        # Info label
        info_label = QLabel("Select which plots to visualize after running simulation")
        info_label.setStyleSheet("color: #ffffff; font-size: 11pt; font-weight: bold;")
        layout.addWidget(info_label)
        
        # Plot selection group
        plot_group = QGroupBox("Available Plots")
        plot_layout = QVBoxLayout()
        
        # Create checkboxes for each plot type
        self.plot_checkboxes = {}
        
        plot_types = [
            ("pressure_profiles", "Pressure Profiles (Spatial Evolution)", 
             "Pressure distribution along pipeline at different times"),
            ("pressure_time_series", "Pressure Time Series", 
             "Pressure vs time at inlet, midpoint, and outlet"),
            ("pressure_time_series_interactive", "Interactive Pressure Time Series", 
             "Interactive pressure plot - Click on plot, then use buttons to add/remove time markers"),
            ("pressure_heatmap", "Pressure Heatmap (2D)", 
             "2D heatmap of pressure evolution in space and time"),
            ("mass_flow_profiles", "Mass Flow Profiles (Spatial Evolution)", 
             "Mass flow rate distribution along pipeline at different times"),
            ("temperature_profile", "Temperature Profile", 
             "Temperature distribution along pipeline over time"),
            ("density_profiles", "Density Profiles (Spatial Evolution)", 
             "Density distribution along pipeline at different times"),
            ("viscosity_profiles", "Viscosity Profiles (Spatial Evolution)", 
             "Viscosity distribution along pipeline at different times"),
            ("boundary_flows", "Boundary Mass Flows", 
             "Mass flow boundary conditions over time"),
            ("boundary_temps", "Boundary Temperatures", 
             "Temperature boundary conditions over time"),
            ("mass_flow_heatmap", "Mass Flow Heatmap", 
             "2D heatmap of mass flow evolution in space and time"),
            ("line_pack", "Line Pack Evolution", 
             "Total gas inventory in pipeline over time"),
            ("elevation_profile", "Pipeline Elevation Profile", 
             "Elevation vs distance along pipeline"),
            ("mass_conservation", "Mass Conservation Analysis", 
             "Verification of mass conservation accuracy")
        ]
        
        for key, name, tooltip in plot_types:
            checkbox = QCheckBox(name)
            checkbox.setToolTip(tooltip)
            checkbox.setStyleSheet("font-size: 10pt;")
            self.plot_checkboxes[key] = checkbox
            plot_layout.addWidget(checkbox)
        
        plot_group.setLayout(plot_layout)
        layout.addWidget(plot_group)
        
        # Selection buttons
        select_layout = QHBoxLayout()
        select_layout.setSpacing(15)  # Add spacing between buttons
        
        select_all_btn = QPushButton("  ✔  Select All")
        select_all_btn.clicked.connect(self.select_all_plots)
        select_all_btn.setToolTip("Select all available plots")
        
        deselect_all_btn = QPushButton("✗ Deselect All")
        deselect_all_btn.clicked.connect(self.deselect_all_plots)
        deselect_all_btn.setToolTip("Deselect all plots")
        
        select_layout.addWidget(select_all_btn)
        select_layout.addWidget(deselect_all_btn)
        select_layout.addStretch()
        
        layout.addSpacing(10)
        layout.addLayout(select_layout)
        layout.addSpacing(10)
        
        # Visualization buttons
        viz_group = QGroupBox("Visualization Options")
        viz_layout = QVBoxLayout()
        
        # Add spacing before buttons
        viz_layout.addSpacing(15)
        
        # View selected plots button
        self.view_selected_btn = QPushButton("🔍  View Selected Plots")
        self.view_selected_btn.clicked.connect(self.view_selected_plots)
        self.view_selected_btn.setEnabled(False)
        self.view_selected_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a4a4a;
                font-weight: bold;
                font-size: 12px;
                min-height: 30px;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
            }
        """)
        self.view_selected_btn.setToolTip("Open selected plots in separate windows")
        viz_layout.addWidget(self.view_selected_btn)
        
        # View all plots button
        self.view_all_btn = QPushButton("View All Plots")
        self.view_all_btn.clicked.connect(self.view_all_plots)
        self.view_all_btn.setEnabled(False)
        self.view_all_btn.setToolTip("Open all plots together")
        viz_layout.addWidget(self.view_all_btn)
        
        # Add spacing after buttons
        viz_layout.addSpacing(15)
        
        viz_info = QLabel("⚠️     Note: Run simulation first to enable plot viewing")
        viz_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        viz_layout.addWidget(viz_info)
        
        viz_group.setLayout(viz_layout)
        layout.addWidget(viz_group)
        
        layout.addStretch()
        return widget

    def select_all_plots(self):
        """Select all plot checkboxes."""
        for checkbox in self.plot_checkboxes.values():
            checkbox.setChecked(True)
    
    def deselect_all_plots(self):
        """Deselect all plot checkboxes."""
        for checkbox in self.plot_checkboxes.values():
            checkbox.setChecked(False)

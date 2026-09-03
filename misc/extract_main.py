import ast

def extract_methods(source_path, target_path, keep_methods):
    with open(source_path, 'r') as f:
        source = f.read()

    tree = ast.parse(source)
    class_node = tree.body[0]
    
    # We will build the new file as text by slicing the original source
    lines = source.splitlines()
    
    out_lines = []
    
    imports = """import sys
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget, QGroupBox,
    QLabel, QLineEdit, QPushButton, QTextEdit, QComboBox, QCheckBox,
    QScrollArea, QSpinBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem,
    QSplitter, QMessageBox, QFileDialog, QHeaderView, QDateTimeEdit, QGridLayout
)
from PyQt6.QtCore import Qt, QTimer, QDateTime, QUrl
from PyQt6.QtGui import QPalette, QColor, QFont, QPixmap, QDesktopServices

from GUI.tabs.pipeline import PipelineTabMixin
from GUI.tabs.fluid import FluidTabMixin
from GUI.tabs.simulation import SimulationTabMixin
from GUI.tabs.boundary import BoundaryTabMixin
from GUI.tabs.steady_state import SteadyStateMatchingTabMixin
from GUI.tabs.transient import TransientMatchingTabMixin
from GUI.tabs.results import ResultsTabMixin
from GUI.tabs.export import ExportTabMixin

from GUI.threads import SimulationThread
import ISGpipelineModel as ISG

"""
    out_lines.append(imports)
    
    class_def = f"class PipelineSimulatorGUI(QMainWindow, PipelineTabMixin, FluidTabMixin, SimulationTabMixin, BoundaryTabMixin, SteadyStateMatchingTabMixin, TransientMatchingTabMixin, ResultsTabMixin, ExportTabMixin):"
    out_lines.append(class_def)
    out_lines.append('    """Main GUI window for pipeline simulator."""')
    
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in keep_methods:
                start = node.lineno - 1
                end = node.end_lineno
                
                # Check for decorators
                if node.decorator_list:
                    start = node.decorator_list[0].lineno - 1
                    
                out_lines.append("")
                out_lines.extend(lines[start:end])
                
    with open(target_path, 'w') as f:
        f.write("\n".join(out_lines))
        f.write("\n")

keep_methods = [
    '__init__', 'init_ui', 'initialize_boundary_tables', 'apply_dark_theme',
    'load_logo_pixmap', 'get_repo_path', 'update_logo_size', 'create_input_panel',
    'create_output_panel', 'append_log', 'clear_log', 'update_progress_bar',
    'run_simulation', 'on_simulation_finished', 'on_simulation_error',
    'on_simulation_log', 'update_plot_timer'
]

extract_methods("GUI_PipelineSimulatorGUI_only.py", "GUI/main_window.py", keep_methods)

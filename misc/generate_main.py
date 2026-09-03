import ast
import glob
import os

def get_extracted_methods(directory):
    extracted = set()
    for file in glob.glob(os.path.join(directory, '*.py')):
        if os.path.basename(file) == '__init__.py':
            continue
        with open(file, 'r') as f:
            try:
                tree = ast.parse(f.read())
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        for item in node.body:
                            if isinstance(item, ast.FunctionDef):
                                extracted.add(item.name)
            except Exception as e:
                print(f"Error parsing {file}: {e}")
    return extracted

extracted_methods = get_extracted_methods('GUI/tabs')
print(f"Extracted methods ({len(extracted_methods)}): {sorted(list(extracted_methods))}")

# Now build main_window.py by keeping all methods not in extracted_methods
with open('GUI_PipelineSimulatorGUI_only.py', 'r') as f:
    source = f.read()

tree = ast.parse(source)
class_node = tree.body[0]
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
from GUI.dialogs import CompositionDialog
import ISGpipelineModel as ISG

"""
out_lines.append(imports)

class_def = f"class PipelineSimulatorGUI(QMainWindow, PipelineTabMixin, FluidTabMixin, SimulationTabMixin, BoundaryTabMixin, SteadyStateMatchingTabMixin, TransientMatchingTabMixin, ResultsTabMixin, ExportTabMixin):"
out_lines.append(class_def)
out_lines.append('    """Main GUI window for pipeline simulator."""')

for node in class_node.body:
    if isinstance(node, ast.FunctionDef):
        if node.name not in extracted_methods:
            start = node.lineno - 1
            end = node.end_lineno
            if node.decorator_list:
                start = node.decorator_list[0].lineno - 1
            out_lines.append("")
            out_lines.extend(lines[start:end])

with open('GUI/main_window.py', 'w') as f:
    f.write("\n".join(out_lines))
    f.write("\n")
print("GUI/main_window.py regenerated!")

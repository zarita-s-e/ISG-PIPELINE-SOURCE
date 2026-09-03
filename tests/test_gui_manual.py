import sys
import os
import pandas as pd
import numpy as np
from PyQt6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem
from PyQt6.QtCore import QDateTime, Qt
from unittest.mock import MagicMock, patch
from datetime import datetime

# Create a minimal QApplication for tests
app = QApplication([])

from GUI import PipelineSimulatorGUI

def test_manual():
    print("Initializing GUI mock...")
    with patch('GUI.PipelineSimulatorGUI.init_ui'):
        gui = PipelineSimulatorGUI()
        gui.start_datetime = MagicMock()
        gui.end_datetime = MagicMock()
        gui.output_text = MagicMock()
        gui.inlet_transition_input = {'spinbox': MagicMock(), 'label': MagicMock()}
        gui.inlet_transition_input['spinbox'].value.return_value = 0.167
        gui.outlet_transition_input = {'spinbox': MagicMock(), 'label': MagicMock()}
        gui.outlet_transition_input['spinbox'].value.return_value = 0.5
        gui.inlet_individual_check = MagicMock()
        gui.outlet_individual_check = MagicMock()
        gui.inlet_table = MagicMock() # Set placeholder
        gui.outlet_table = MagicMock() # Set placeholder
        
        # Mock set_datetime_cell and others
        gui.set_datetime_cell = MagicMock()

    print("Testing CSV Import...")
    table = QTableWidget(0, 3)
    table.setHorizontalHeaderLabels(["Date/Time", "Value", "Transition (h)"])
    
    # Get absolute path to the test CSV relative to this script
    test_dir = os.path.dirname(os.path.abspath(__file__))
    test_csv = os.path.join(test_dir, "test_bc.csv")
    with patch('PyQt6.QtWidgets.QFileDialog.getOpenFileName', return_value=(test_csv, "CSV")), \
         patch('PyQt6.QtWidgets.QMessageBox.critical'), \
         patch.object(gui, 'inlet_table', table), \
         patch.object(gui, 'inlet_individual_check', MagicMock(isChecked=lambda: True)):
        
        gui.import_boundary_csv(table)
        print(f"Imported row count: {table.rowCount()}")
        assert table.rowCount() == 3
        assert table.item(0, 1).text() == "1.2"
        assert table.item(0, 2).text() == "0.1"

    print("Testing Validation...")
    table = QTableWidget(2, 3)
    gui.start_datetime.dateTime.return_value.toPyDateTime.return_value = datetime(2026, 2, 8, 10, 0, 0)
    gui.end_datetime.dateTime.return_value.toPyDateTime.return_value = datetime(2026, 2, 8, 18, 0, 0)
    
    # Mock get_datetime_from_cell
    gui.get_datetime_from_cell = MagicMock(side_effect=[
        datetime(2026, 2, 8, 11, 0, 0),
        datetime(2026, 2, 8, 14, 0, 0)
    ])
    
    table.setItem(0, 1, QTableWidgetItem("0.5"))
    table.setItem(0, 2, QTableWidgetItem("0.2"))
    table.setItem(1, 1, QTableWidgetItem("1.0"))
    table.setItem(1, 2, QTableWidgetItem("0.5"))
    
    times, values, transitions = gui.validate_boundary_table(table, "Inlet")
    print(f"Validated times: {times}")
    assert np.allclose(times, [1.0, 4.0])
    assert np.allclose(values, [0.5, 1.0])
    assert np.allclose(transitions, [0.2, 0.5])

    print("ALL MANUAL TESTS PASSED")

if __name__ == "__main__":
    from datetime import datetime
    try:
        test_manual()
    except Exception as e:
        print(f"TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

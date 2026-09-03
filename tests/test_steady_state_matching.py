import sys
import unittest
from unittest.mock import MagicMock, patch
from PyQt6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem

# Create a minimal QApplication for tests
app = QApplication.instance()
if app is None:
    app = QApplication([])

from GUI import PipelineSimulatorGUI, SteadyStateMatchingThread

class TestSteadyStateMatching(unittest.TestCase):
    
    @patch('GUI.PipelineSimulatorGUI.get_config_dict')
    @patch('GUI.PipelineSimulatorGUI.init_ui')
    def test_run_steady_state_matching_parsing(self, mock_init, mock_get_config):
        print("\nTesting GUI Table Parsing for Steady State ...")
        # Create GUI instance without running init_ui
        gui = PipelineSimulatorGUI()
        
        # Manually create the table that would normally be created in init_ui
        gui.ss_matching_table = QTableWidget(2, 5)
        # Row 0: valid data
        gui.ss_matching_table.setItem(0, 0, QTableWidgetItem("200.0"))
        gui.ss_matching_table.setItem(0, 1, QTableWidgetItem("75.0"))
        gui.ss_matching_table.setItem(0, 2, QTableWidgetItem("50.0"))
        gui.ss_matching_table.setItem(0, 3, QTableWidgetItem("30.0"))
        gui.ss_matching_table.setItem(0, 4, QTableWidgetItem("25.0"))
        # Row 1: invalid data (missing columns)
        gui.ss_matching_table.setItem(1, 0, QTableWidgetItem("150.0"))
        # empty cells...
        
        gui.ss_run_btn = MagicMock()
        gui.ss_status_label = MagicMock()
        gui.ss_result_roughness = MagicMock()
        gui.ss_result_error = MagicMock()
        gui.output_text = MagicMock()
        
        gui.ss_lower_bound = MagicMock()
        gui.ss_lower_bound.value.return_value = 0.04
        gui.ss_upper_bound = MagicMock()
        gui.ss_upper_bound.value.return_value = 0.08
        gui.ss_maxiter = MagicMock()
        gui.ss_maxiter.value.return_value = 50
        gui.ss_xatol = MagicMock()
        gui.ss_xatol.value.return_value = 1e-6
        
        mock_config = {'pipeline': {}, 'fluid': {}, 'data_files': {}}
        mock_get_config.return_value = mock_config
        
        # Patch the thread so we don't actually start it
        with patch('GUI.tabs.steady_state.SteadyStateMatchingThread') as MockThread:
            gui.run_steady_state_matching()
            
            # Verify parsed data
            MockThread.assert_called_once()
            args, kwargs = MockThread.call_args
            data_rows = args[0]
            self.assertEqual(len(data_rows), 1) # Only one valid row parsed
            self.assertEqual(data_rows[0]['flow'], 200.0)
            self.assertEqual(data_rows[0]['p_in'], 75.0)
            self.assertEqual(data_rows[0]['p_out'], 50.0)
            self.assertEqual(data_rows[0]['T_in'], 30.0)
            
    @patch('Engine.load_elevation_profile')
    @patch('Engine.create_property_functions_from_npz')
    @patch('Engine.solve_steady_state')
    @patch('GUI.threads.minimize_scalar')
    def test_steady_state_matching_thread(self, mock_minimize, mock_solve_ss, mock_create_props, mock_elev):
        print("\nTesting Steady State Optimization Thread (Mass Flow Residual) ...")
        import numpy as np
        
        # Mock minimize_scalar result
        mock_res = MagicMock()
        mock_res.success = True
        mock_res.x = 0.000045 # 0.045 mm optimal roughness
        mock_minimize.return_value = mock_res
        
        # Mock property generation
        mock_rho = MagicMock(return_value=50.0)
        mock_drho = MagicMock()
        mock_visc = MagicMock()
        mock_create_props.return_value = (mock_rho, mock_drho, mock_visc)
        
        # Mock solve_steady_state to set mass_flow to match the measured value
        def solve_side_effect(p_config, f_config, op_cond, rho_func, friction_func, g=9.80665):
            op_cond.mass_flow = 114.0  # Match row['flow'] for zero error
            return [7000000, 6000000, 5101325]
        mock_solve_ss.side_effect = solve_side_effect
        
        # Mock elevation
        mock_elev.return_value = [0.0] * 9
        
        data_rows = [{
            'flow': 114.0, 'p_in': 70.05, 'p_out': 67.77, 
            'T_in': 46.0, 'T_out': 17.86
        }]
        
        # Dummy configuration that thread expects (flat dict)
        config_dict = {
            'length': 450085.0, 
            'diameter': 1.0, 
            'roughness': 0.001, 
            'elevation_change': 289.0, 
            'n_nodes': 10,
            'fluid_name': 'Methane',
            'pvt_file': 'dummy.npz', 
            'elevation_file': ''
        }
        
        thread = SteadyStateMatchingThread(data_rows, config_dict)
        
        # Connect signals to track outputs without actual Qt event loop jumping
        self.finished_result = None
        self.error_result = None
        
        def on_finished(res):
            self.finished_result = res
            
        def on_error(err):
            self.error_result = err
            print(f"THREAD ERROR: {err}")
            
        def on_log(msg):
            pass
            
        thread.finished.connect(on_finished)
        thread.error.connect(on_error)
        thread.debug_log.connect(on_log)
        
        # Run thread logic synchronously
        thread.run()
        
        # Verify success
        self.assertIsNotNone(self.finished_result, f"Thread failed with error: {self.error_result}")
        self.assertTrue(self.finished_result['success'])
        self.assertAlmostEqual(self.finished_result['optimal_roughness_mm'], 0.045)
        self.assertIn('mae_mf', self.finished_result)
        
        # Verify the mocked functions were called
        mock_create_props.assert_called()

if __name__ == '__main__':
    unittest.main()

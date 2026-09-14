import sys
import unittest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

from engine.geo_kc_calibration import run_geo_calibration_gui

class TestTransientMatching(unittest.TestCase):

    @patch('engine.geo_kc_calibration.load_density_interpolator')
    @patch('engine.geo_kc_calibration.plot')
    def test_run_geo_calibration_gui(self, mock_plot, mock_load_density):
        # Setup mock data
        dates = pd.date_range("2026-02-06", periods=5, freq='h')
        df = pd.DataFrame({
            'DATE': dates,
            'INLET Q': [100.0, 101.0, 102.0, 99.0, 100.0],
            'INLET P': [70.0, 70.1, 70.2, 70.1, 70.0],
            'INLET T': [50.0, 50.1, 49.9, 50.0, 50.0],
            'OUTLET Q': [95.0, 96.0, 97.0, 96.0, 95.0],
            'OUTLET P': [50.0, 49.9, 49.8, 49.9, 50.0],
            'OUTLET T': [20.0, 20.1, 19.9, 20.0, 20.0]
        })
        
        pipeline_config = {'length': 100_000.0, 'diameter': 1.0}
        
        # Mock density interpolator to return constant values matching input shape
        mock_interp = MagicMock()
        mock_interp.side_effect = lambda pts: np.full(len(pts), 50.0)
        mock_load_density.return_value = mock_interp
        
        models = run_geo_calibration_gui(df, pipeline_config, 'dummy.npz')

        # Checking Calibrated model (simplified: constant k_c mean + drift only)
        self.assertIn('calibrated', models)
        self.assertIn('kc_mean', models['calibrated'])
        self.assertIn('prediction', models['calibrated'])
        self.assertIn('drift_kg_per_h', models['calibrated'])
        self.assertIn('eps_inlet_kg_per_s', models['calibrated'])

        # Verify no coefficients (model is now simplified to constant k_c)
        self.assertNotIn('coefficients', models['calibrated'])

        # Verify plot was called to save HTML
        mock_plot.assert_called_once()
        args, kwargs = mock_plot.call_args
        self.assertIn('filename', kwargs)
        self.assertTrue(str(kwargs['filename']).endswith('geo_kc_calibration_result.html'))

if __name__ == '__main__':
    unittest.main()

import unittest
import numpy as np
from engine import create_step_boundary_condition, create_temperature_boundary_condition

class TestBoundaryLogic(unittest.TestCase):
    def test_step_bc_scalar_transition(self):
        # Test original scalar transition logic
        base_value = 100.0
        times_hr = np.array([1.0, 2.0])
        multipliers = np.array([0.5, 1.0])
        transition = 3600.0 # 1 hour
        
        bc_func = create_step_boundary_condition(base_value, times_hr, multipliers, transition)
        
        # At t=0, it should be the same as the first multiplier's "previous" state (implicit 1.0 or first multiplier)
        # Note: In the code, current_val starts as multipliers[0] * base_value
        self.assertEqual(bc_func(0), 50.0)
        
        # At t=3600 (1hr), start of first transition
        self.assertEqual(bc_func(3600), 50.0)
        
        # At t=7200 (2hr), end of first transition
        # But wait, there are two steps. 
        # Loop i=0: t_start=3600, t_end=3600+3600=7200. Value goes from 50 to 50 (since multipliers[0]=0.5)
        # Loop i=1: t_start=7200, t_end=7200+3600=10800. Value goes from 50 to 100.
        
        self.assertEqual(bc_func(7200), 50.0)
        self.assertAlmostEqual(bc_func(9000), 75.0) # Midpoint of second transition
        self.assertEqual(bc_func(10800), 100.0)

    def test_step_bc_array_transition(self):
        # Test new array transition logic
        base_value = 100.0
        times_hr = np.array([1.0, 3.0])
        multipliers = np.array([0.5, 1.0])
        transitions = np.array([1800.0, 3600.0]) # 0.5hr and 1.0hr
        
        bc_func = create_step_boundary_condition(base_value, times_hr, multipliers, transitions)
        
        # Initial
        self.assertEqual(bc_func(0), 50.0)
        
        # First step: starts at 1hr (3600s), ends at 1.5hr (5400s)
        self.assertEqual(bc_func(3600), 50.0)
        self.assertEqual(bc_func(5400), 50.0)
        
        # Second step: starts at 3hr (10800s), ends at 4hr (14400s)
        self.assertEqual(bc_func(10800), 50.0)
        self.assertAlmostEqual(bc_func(12600), 75.0) # Midpoint (10800 + 14400)/2 = 12600
        self.assertEqual(bc_func(14400), 100.0)

    def test_temp_bc_array_transition(self):
        # Similar test for temperature
        times_hr = np.array([1.0, 4.0])
        values = np.array([300.0, 310.0])
        transitions = np.array([3600.0, 7200.0])
        
        # Note: current_val starts as values[0]
        bc_func = create_temperature_boundary_condition(times_hr, values, transitions)
        
        self.assertEqual(bc_func(0), 300.0)
        self.assertEqual(bc_func(3600), 300.0)
        self.assertEqual(bc_func(7200), 300.0) # End of first "ramp" (which is flat 300->300)
        
        self.assertEqual(bc_func(14400), 300.0) # Start of second ramp (4hr)
        self.assertAlmostEqual(bc_func(18000), 305.0) # Mid-ramp (4hr + 1hr = 5hr = 18000s)
        self.assertEqual(bc_func(21600), 310.0) # End of second ramp (4hr + 2hr = 6hr = 21600s)

if __name__ == '__main__':
    unittest.main()

"""
==================================================================================
PIPELINE TRANSIENT SIMULATION - GUI APPLICATION
==================================================================================
A PyQt6 GUI for controlling and visualizing the pipeline flow simulator.

AUTHOR: ISG HRM TECH-PUITS ZARITA Salah Eddine
DATE: November 2025
==================================================================================
"""

import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QGroupBox, QLabel, QLineEdit, QPushButton, QTextEdit,
    QComboBox, QCheckBox, QScrollArea, QSpinBox, QDoubleSpinBox,
    QTableWidget, QTableWidgetItem, QSplitter, QMessageBox, QFileDialog, QHeaderView,
    QDialog, QDateTimeEdit, QGridLayout
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QDateTime
from PyQt6.QtGui import QPalette, QColor, QFont, QPixmap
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
# Import the simulation module
import ISGpipelineModel as ISG


from engine.utils import normalize_composition, NumpyEncoder


class PVTGenerationThread(QThread):
    """Worker thread for generating PVT lookup tables without blocking GUI."""
    
    finished = pyqtSignal(str, dict)  # output_file, validation_stats
    error = pyqtSignal(str)
    progress = pyqtSignal(str)  # Progress messages
    
    def __init__(self, config):
        super().__init__()
        self.config = config
    
    def run(self):
        """Generate PVT lookup table in background thread."""
        try:
            import PVT_lookup
            
            # Create generator
            self.progress.emit("Initializing generator...")
            generator = PVT_lookup.GasPropertyTableGenerator(self.config)
            
            # Step 1: Compute properties
            self.progress.emit("Computing gas properties...")
            generator.fill_property_grids()
            
            # Step 2: Handle invalid points
            if generator.failed_points > 0:
                self.progress.emit(f"Handling {generator.failed_points} invalid points...")
                generator.handle_invalid_points()
            
            # Step 3: Validate
            self.progress.emit("Validating results...")
            validation_stats = generator.validate_table()
            self.progress.emit(f"Success rate: {validation_stats['success_rate']:.1f}%")
            
            # Step 4: Save NPZ file
            self.progress.emit("Saving NPZ file...")
            output_file = generator.save_lookup_table()
            self.progress.emit(f"✓ NPZ file created: {Path(output_file).name}")
            
            # Step 5: Generate plots
            self.progress.emit("Generating 3D surface plots...")
            generator.plot_property_surfaces_plotly(save_plots=True)
            
            self.progress.emit("Generating contour plots...")
            generator.plot_property_contours_plotly(save_plots=True)
            
            self.progress.emit("✓ HTML plots generated successfully")
            
            # Signal completion
            self.finished.emit(output_file, validation_stats)
            
        except Exception as e:
            self.error.emit(str(e))


class PVTGenerationThreadMulti(QThread):
    """Worker thread for generating multi-component PVT lookup tables without blocking GUI."""
    
    finished = pyqtSignal(str, dict)  # output_file, validation_stats
    error = pyqtSignal(str)
    progress = pyqtSignal(str)  # Progress messages
    
    def __init__(self, config):
        super().__init__()
        self.config = config
    
    def run(self):
        """Generate multi-component PVT lookup table in background thread."""
        try:
            import PVT_lookup_multicomponent as PVT_multi
            
            # Create generator
            self.progress.emit("Initializing multi-component generator...")
            generator = PVT_multi.MultiComponentGasPropertyTableGenerator(self.config)
            
            # Step 1: Compute properties
            self.progress.emit("Computing gas mixture properties...")
            generator.fill_property_grids()
            
            # Step 2: Handle invalid points
            if generator.failed_points > 0:
                self.progress.emit(f"Handling {generator.failed_points} invalid points...")
                generator.handle_invalid_points()
            
            # Step 3: Validate
            self.progress.emit("Validating results...")
            validation_stats = generator.validate_table()
            self.progress.emit(f"Success rate: {validation_stats['success_rate']:.1f}%")
            
            # Step 4: Save NPZ file
            self.progress.emit("Saving NPZ file...")
            output_file = generator.save_lookup_table()
            self.progress.emit(f"✓ NPZ file created: {Path(output_file).name}")
            
            # Step 5: Generate plots
            self.progress.emit("Generating 3D surface plots...")
            generator.plot_property_surfaces_plotly(save_plots=True)
            
            self.progress.emit("Generating contour plots...")
            generator.plot_property_contours_plotly(save_plots=True)
            
            self.progress.emit("✓ HTML plots generated successfully")
            
            # Signal completion
            self.finished.emit(output_file, validation_stats)
            
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_msg)


class SimulationThread(QThread):
    """Worker thread for running simulation without blocking GUI."""
    
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    log = pyqtSignal(str)
    
    def __init__(self, config_dict):
        super().__init__()
        self.config = config_dict
        

    def run(self):
        """Execute the simulation in a separate thread."""
        try:
            # Redirect stdout to capture print statements
            output_buffer = io.StringIO()
            
            with contextlib.redirect_stdout(output_buffer):
                # Create configuration objects
                pipeline = ISG.PipelineConfig(
                    length=self.config['length'],
                    diameter=self.config['diameter'],
                    roughness=self.config['roughness'],
                    elevation_change=self.config['elevation_change'],
                    n_nodes=self.config['n_nodes']
                )
                
                fluid = ISG.FluidConfig(
                    name=self.config['fluid_name'],
                    viscosity=None  # Will be loaded from NPZ
                )
                
                operating = ISG.OperatingConditions(
                    mass_flow=self.config['mass_flow'],
                    p_inlet=self.config['p_inlet'],
                    p_outlet=self.config['p_outlet'],
                    T_inlet=self.config['T_inlet'],
                    T_outlet=self.config['T_outlet'],
                    hrm_trip_pressure=self.config.get('hrm_trip_pressure')
                )
                
                simulation_config = ISG.SimulationConfig(
                    t_end=self.config['t_end'],
                    rtol=self.config['rtol'],
                    atol=self.config['atol'],
                    max_step=self.config['max_step'],
                    use_lookup_table=False,  # Always False when using NPZ
                    use_lru_cache=self.config['use_lru_cache'],
                    lookup_table_points=2000  # Fixed default value
                )
                
                # NEW: Create DataFilesConfig
                data_files = ISG.DataFilesConfig(
                    pvt_lookup_file=self.config['pvt_file'],
                    elevation_file=self.config['elevation_file']
                )
            

            






                # Create boundary conditions based on mode
                boundary_conditions_override = None
                inlet_schedule = None
                outlet_schedule = None
                inlet_temp_schedule = None
                outlet_temp_schedule = None
                
                if self.config['bc_mode'] == 'multiplier':
                    inlet_schedule = {
                        'times_hr': self.config['inlet_times_hr'],
                        'multipliers': self.config['inlet_multipliers'],
                        'transition_time': self.config['inlet_transition']
                    }
                    outlet_schedule = {
                        'times_hr': self.config['outlet_times_hr'],
                        'multipliers': self.config['outlet_multipliers'],
                        'transition_time': self.config['outlet_transition']
                    }
                    # Temperature schedules remain None - use constant temps from operating conditions
                    inlet_temp_schedule = None
                    outlet_temp_schedule = None
                    
                elif self.config['bc_mode'] == 'absolute':
                    # Create absolute boundary conditions
                    # This helper function is from your original GUI.py
                    from scipy.interpolate import interp1d
                    def make_absolute_bc(times_hr, values, transition):
                        time_points = []
                        flow_vals = []
                        
                        if len(times_hr) == 0:
                            # Should not happen if tables are validated, but as a fallback
                            return lambda t: values[0] if len(values) > 0 else 0.0

                        current_val = values[0]
                        
                        for i in range(len(times_hr)):
                            t_start = times_hr[i] * 3600.0
                            new_val = values[i]
                            
                            # Get transition for this step
                            if isinstance(transition, (np.ndarray, list)):
                                t_trans = float(transition[i])
                            else:
                                t_trans = float(transition)
                            
                            if i > 0 and t_start < time_points[-1]:
                                # Avoid time travel, just set new value at previous end
                                time_points.pop()
                                flow_vals.pop()
                                time_points.append(t_start)
                                flow_vals.append(new_val)
                            else:
                                time_points.append(t_start)
                                flow_vals.append(current_val)
                                time_points.append(t_start + t_trans)
                                flow_vals.append(new_val)
                            
                            current_val = new_val
                        
                        time_points.append(1e10) # Extrapolate last value
                        flow_vals.append(current_val)
                        
                        interp_func = interp1d(
                            np.array(time_points),
                            np.array(flow_vals),
                            kind='linear',
                            bounds_error=False,
                            fill_value=(flow_vals[0], flow_vals[-1])
                        )
                        
                        return lambda t: float(interp_func(t))
                    
                    # Create flow functions
                    inlet_func = make_absolute_bc(
                        self.config['inlet_times_hr'],
                        self.config['inlet_abs_values'],
                        self.config['inlet_transition']
                    )
                    
                    outlet_func = make_absolute_bc(
                        self.config['outlet_times_hr'],
                        self.config['outlet_abs_values'],
                        self.config['outlet_transition']
                    )

                    # Temperature functions: use constant temps from operating conditions
                    # Create simple constant functions
                    T_inlet_const = operating.T_inlet
                    T_outlet_const = operating.T_outlet
                    inlet_temp_func = lambda t: T_inlet_const
                    outlet_temp_func = lambda t: T_outlet_const
                    
                    boundary_conditions_override = ISG.BoundaryConditions(
                        inlet_flow_func=inlet_func,
                        outlet_flow_func=outlet_func,
                        Tinlet_func=inlet_temp_func,
                        Toutlet_func=outlet_temp_func
                    )
                

                # Run simulation 
                results = ISG.run_pipeline_simulation(
                    pipeline, fluid, operating, simulation_config,
                    data_files_config=data_files,  # NEW PARAMETER
                    boundary_conditions_override=boundary_conditions_override,
                    inlet_schedule_override=inlet_schedule,
                    outlet_schedule_override=outlet_schedule,
                    inlet_temp_schedule_override=inlet_temp_schedule,
                    outlet_temp_schedule_override=outlet_temp_schedule,
                    kc_multiplier=float(self.config.get('kc_multiplier', 1.0) or 1.0),
                    kc_model=self.config.get('kc_model'),
                    drift_info=self.config.get('drift_info'),
                    verbose=True
                )




                # Add configuration for plotting
                results['config'] = {
                    'pipeline': pipeline,
                    'fluid': fluid,
                    'operating': operating,
                    'simulation': simulation_config
                }
                
                # Add datetime information for plotting
                if 'simulation_start_datetime' in self.config:
                    results['simulation_start_datetime'] = self.config['simulation_start_datetime']
                
                # Add HRM trip detection
                if 'hrm_trip_pressure' in self.config:
                    trip_events = self.detect_hrm_trips(results, self.config['hrm_trip_pressure'])
                    results['trip_events'] = trip_events
                
            # Emit captured output
            self.log.emit(output_buffer.getvalue())
            
            # Emit results
            self.finished.emit(results)
            
        except Exception as e:
            import traceback
            error_msg = f"{type(e).__name__}: {str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_msg)
    
    def detect_hrm_trips(self, results, hrm_trip_pressure_pa):
        """Detect HRM trip events based on intersection of outlet pressure curve and trip threshold."""
        import numpy as np
        from datetime import timedelta
        
        times = results['times']
        pressures = results['pressures']  # Shape: (n_times, n_nodes)
        
        # Debug: Check pressure array shape and get outlet pressure
        print(f"Pressure array shape: {pressures.shape}")
        
        # Get outlet pressure (last node) - check if we need [:, -1] or [-1, :]
        if pressures.shape[0] == len(times):
            # Shape is (n_times, n_nodes)
            outlet_pressures = pressures[:, -1]
        else:
            # Shape is (n_nodes, n_times) 
            outlet_pressures = pressures[-1, :]
        
        trip_events = []
        
        print(f"Trip pressure threshold: {(hrm_trip_pressure_pa - 101325)/1e5:.2f} barg ({hrm_trip_pressure_pa/1e5:.2f} bara)")
        
        # Debug: Show outlet pressure range
        outlet_min_barg = (np.min(outlet_pressures) - 101325) / 1e5
        outlet_max_barg = (np.max(outlet_pressures) - 101325) / 1e5
        trip_threshold_barg = (hrm_trip_pressure_pa - 101325) / 1e5
        
        print(f"Outlet pressure range: {outlet_min_barg:.2f} to {outlet_max_barg:.2f} barg")
        print(f"Checking for crossings with {trip_threshold_barg:.2f} barg threshold...")
        
        # Find intersections between outlet pressure curve and trip threshold
        # Look for sign changes in (pressure - threshold)
        pressure_diff = outlet_pressures - hrm_trip_pressure_pa
        
        trip_found = False
        
        for i in range(len(pressure_diff) - 1):
            current_diff = pressure_diff[i]
            next_diff = pressure_diff[i + 1]
            
            # Check for crossing from above to below threshold (trip activation)
            if current_diff >= 0 and next_diff < 0:
                print(f"Found trip activation crossing at index {i}")
                
                # Interpolate to find exact intersection time
                t1, t2 = times[i], times[i + 1]
                p1, p2 = outlet_pressures[i], outlet_pressures[i + 1]
                
                # Linear interpolation to find intersection time
                # pressure = p1 + (p2 - p1) * (t - t1) / (t2 - t1) = hrm_trip_pressure_pa
                # Solve for t: t = t1 + (hrm_trip_pressure_pa - p1) * (t2 - t1) / (p2 - p1)
                if p2 != p1:  # Avoid division by zero
                    intersection_time = t1 + (hrm_trip_pressure_pa - p1) * (t2 - t1) / (p2 - p1)
                else:
                    intersection_time = t1
                
                trip_event = {
                    'time': intersection_time,
                    'type': 'HRM_TRIP_START',
                    'description': f'HRM Trip activated at intersection',
                    'pressure_pa': hrm_trip_pressure_pa,
                    'pressure_barg': (hrm_trip_pressure_pa - 101325) / 1e5
                }
                trip_events.append(trip_event)
                
                # Format time for display
                start_dt = results.get('simulation_start_datetime')
                if start_dt:
                    trip_dt = start_dt + timedelta(seconds=float(intersection_time))
                    time_str = trip_dt.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    time_str = f"t={intersection_time/3600:.3f} hours"
                
                print(f"🚨 HRM TRIP at {time_str}")
                trip_found = True
                break  # Only detect first trip event
        
        # If no crossings found but pressure goes below threshold, use simple detection
        if not trip_found:
            print("No crossings detected, checking for simple threshold violations...")
            below_threshold = outlet_pressures < hrm_trip_pressure_pa
            
            if np.any(below_threshold):
                # Find first time pressure goes below threshold
                first_below_idx = np.where(below_threshold)[0][0]
                
                trip_event = {
                    'time': times[first_below_idx],
                    'type': 'HRM_TRIP_START', 
                    'description': f'HRM Trip - pressure below threshold',
                    'pressure_pa': outlet_pressures[first_below_idx],
                    'pressure_barg': (outlet_pressures[first_below_idx] - 101325) / 1e5
                }
                trip_events.append(trip_event)
                
                # Format time for display
                start_dt = results.get('simulation_start_datetime')
                if start_dt:
                    trip_dt = start_dt + timedelta(seconds=float(times[first_below_idx]))
                    time_str = trip_dt.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    time_str = f"t={times[first_below_idx]/3600:.3f} hours"
                
                print(f"🚨 HRM TRIP at {time_str}")
        
        return trip_events


class SteadyStateMatchingThread(QThread):
    """Worker thread for optimizing pipe roughness based on steady-state data."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)
    debug_log = pyqtSignal(str)

    def __init__(self, data_rows, config_dict, opt_settings=None):
        super().__init__()
        self.data_rows = data_rows
        self.config_dict = config_dict
        self.opt_settings = opt_settings or {
            'lower_bound_m': 1e-6,
            'upper_bound_m': 10e-3,
            'maxiter': 50,
            'xatol': 1e-6
        }
        
    def run(self):
        try:
            self.progress.emit("Initializing models...")
            pipeline_config = ISG.PipelineConfig(
                length=self.config_dict['length'],
                diameter=self.config_dict['diameter'],
                roughness=self.config_dict['roughness'],
                elevation_change=self.config_dict['elevation_change'],
                n_nodes=self.config_dict['n_nodes']
            )
            
            fluid_config = ISG.FluidConfig(
                name=self.config_dict['fluid_name'],
                viscosity=None
            )
            
            data_files_config = ISG.DataFilesConfig(
                pvt_lookup_file=self.config_dict['pvt_file'],
                elevation_file=self.config_dict['elevation_file']
            )
            
            # Load elevation profile (suppress prints)
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                dz_array = ISG.load_elevation_profile(data_files_config, pipeline_config)
                pipeline_config.dz_array = dz_array
                rho_func, drho_dp_func, viscosity_func = ISG.create_property_functions_from_npz(
                    data_files_config, fluid_config
                )
                fluid_config.viscosity_func = viscosity_func
            finally:
                sys.stdout = old_stdout
            
            lb_mm = self.opt_settings['lower_bound_m'] * 1000.0
            ub_mm = self.opt_settings['upper_bound_m'] * 1000.0
            
            # ── Header ──
            self.debug_log.emit("")
            self.debug_log.emit(f" STEADY STATE ROUGHNESS MATCHING ".center(80, '━'))
            self.debug_log.emit(f"  Pipeline: {pipeline_config.length/1000:.1f} km  |  "
                                f"D = {pipeline_config.diameter*1000:.1f} mm  |  "
                                f"{pipeline_config.n_nodes} nodes")
            self.debug_log.emit(f"  Bounds:   ε ∈ [{lb_mm:.4f}, {ub_mm:.4f}] mm")
            self.debug_log.emit("")
            
            # ── Input data ──
            for i, row in enumerate(self.data_rows):
                self.debug_log.emit(
                    f"  Row {i+1}:  ṁ = {row['flow']:.1f} kg/s   "
                    f"P: {row['p_in']:.2f} → {row['p_out']:.2f} barg   "
                    f"T: {row['T_in']:.1f} → {row['T_out']:.1f} °C"
                )
            
            # ── Iteration table header ──
            self.debug_log.emit("")
            self.debug_log.emit(f"  {'#':>3}   {'ε (mm)':>10}   {'ṁ_solved':>10}   {'Error':>10}   {'SSE':>12}")
            self.debug_log.emit(f"  {'─'*3}   {'─'*10}   {'─'*10}   {'─'*10}   {'─'*12}")
            
            eval_count = [0]
            
            def objective(roughness_m):
                pipeline_config.roughness = roughness_m
                friction_func = ISG.create_friction_factor_function(
                    pipeline_config, fluid_config, rho_func, use_cache=False, verbose=False
                )
                
                sum_sq_error = 0.0
                valid_evals = 0
                solved_flows = []
                
                for row in self.data_rows:
                    op_cond = ISG.OperatingConditions(
                        mass_flow=row['flow'],
                        p_inlet=(row['p_in'] + 1.01325) * 1e5,
                        p_outlet=(row['p_out'] + 1.01325) * 1e5,
                        T_inlet=row['T_in'] + 273.15,
                        T_outlet=row['T_out'] + 273.15
                    )
                    try:
                        # Suppress solve_steady_state internal prints
                        old_out = sys.stdout
                        sys.stdout = io.StringIO()
                        try:
                            ISG.solve_steady_state(
                                pipeline_config, fluid_config, op_cond,
                                rho_func, friction_func, g=9.80665
                            )
                        finally:
                            sys.stdout = old_out
                        
                        error_mf = op_cond.mass_flow - row['flow']
                        sum_sq_error += error_mf**2
                        solved_flows.append(op_cond.mass_flow)
                        valid_evals += 1
                    except Exception:
                        sum_sq_error += 1e10
                        solved_flows.append(float('nan'))
                        
                if valid_evals == 0:
                    return 1e18
                
                eval_count[0] += 1
                roughness_mm = roughness_m * 1000.0
                
                # Log iteration as table row (use first row for display)
                mf_solved = solved_flows[0] if solved_flows else float('nan')
                err = mf_solved - self.data_rows[0]['flow'] if np.isfinite(mf_solved) else float('nan')
                self.debug_log.emit(
                    f"  {eval_count[0]:3d}   {roughness_mm:10.5f}   {mf_solved:10.2f}   {err:+10.3f}   {sum_sq_error:12.4f}"
                )
                return sum_sq_error
            
            self.progress.emit("Optimizing roughness...")
            
            res = minimize_scalar(
                objective, 
                bounds=(self.opt_settings['lower_bound_m'], self.opt_settings['upper_bound_m']),
                method='bounded',
                options={'xatol': self.opt_settings['xatol'], 'maxiter': self.opt_settings['maxiter']}
            )
            
            if res.success:
                opt_roughness_m = res.x
                opt_roughness_mm = opt_roughness_m * 1000.0
                
                # Final verification
                pipeline_config.roughness = opt_roughness_m
                friction_func = ISG.create_friction_factor_function(
                    pipeline_config, fluid_config, rho_func, use_cache=False, verbose=False
                )
                
                total_abs_error_mf = 0.0
                valid_rows = 0
                
                self.debug_log.emit("")
                self.debug_log.emit(f" RESULT ".center(80, '━'))
                self.debug_log.emit(f"  ε_opt = {opt_roughness_mm:.5f} mm")
                self.debug_log.emit("")
                
                for i, row in enumerate(self.data_rows):
                    op_cond = ISG.OperatingConditions(
                        mass_flow=row['flow'],
                        p_inlet=(row['p_in'] + 1.01325) * 1e5,
                        p_outlet=(row['p_out'] + 1.01325) * 1e5,
                        T_inlet=row['T_in'] + 273.15,
                        T_outlet=row['T_out'] + 273.15
                    )
                    try:
                        old_out = sys.stdout
                        sys.stdout = io.StringIO()
                        try:
                            ISG.solve_steady_state(
                                pipeline_config, fluid_config, op_cond,
                                rho_func, friction_func, g=9.80665
                            )
                        finally:
                            sys.stdout = old_out
                        
                        err_mf = abs(op_cond.mass_flow - row['flow'])
                        total_abs_error_mf += err_mf
                        valid_rows += 1
                        self.debug_log.emit(
                            f"  Row {i+1}:  ṁ_predicted = {op_cond.mass_flow:.2f} kg/s  |  "
                            f"ṁ_measured = {row['flow']:.2f} kg/s  |  "
                            f"Δ = {err_mf:.3f} kg/s"
                        )
                    except Exception:
                        pass
                        
                mae_mf = (total_abs_error_mf / valid_rows) if valid_rows > 0 else float('nan')
                self.debug_log.emit(f"  MAE = {mae_mf:.3f} kg/s")
                self.debug_log.emit("")
                
                self.finished.emit({
                    'optimal_roughness_mm': opt_roughness_mm,
                    'mae_mf': mae_mf,
                    'success': True
                })
            else:
                self.error.emit(f"Optimization failed: {res.message}")
                
        except Exception as e:
            import traceback
            self.error.emit(f"Error in optimization thread: {str(e)}\n{traceback.format_exc()}")



class TransientMatchingThread(QThread):
    progress = pyqtSignal(str)
    debug_log = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, data_df, config_dict):
        super().__init__()
        self.data_df = data_df
        self.config_dict = config_dict

    def run(self):
        try:
            import geo_kc_calibration

            def callback(msg):
                self.progress.emit(msg)
                self.debug_log.emit(msg)

            models = geo_kc_calibration.run_geo_calibration_gui(
                self.data_df,
                self.config_dict,
                self.config_dict['pvt_file'],
                callback=callback
            )
            
            self.finished.emit({
                'success': True,
                'models': models
            })
            
        except Exception as e:
            import traceback
            self.error.emit(f"Error in transient matching: {str(e)}\n{traceback.format_exc()}")


class CompositionDialog(QDialog):
    """Dialog for inputting gas composition mole fractions."""
    
    def __init__(self, parent=None, initial_composition=None):
        super().__init__(parent)
        self.setWindowTitle("Define Gas Composition")
        self.setGeometry(200, 200, 800, 650)
        self.setModal(True)
        
        # Apply dark theme matching main GUI
        self.apply_dark_theme()
        
        # Available components (CoolProp names) - FIXED LIST
        self.components = [
            "Methane", "Ethane", "Propane", "n-Butane", "IsoButane",
            "n-Pentane", "Isopentane", "Neopentane", "n-Hexane", "n-Heptane", 
            "n-Octane", "n-Nonane", "n-Decane",
            "Nitrogen", "CarbonDioxide", "Hydrogen", "HydrogenSulfide",
            "Water", "Helium", "Argon", "Oxygen"
        ]
        
        # Default composition (natural gas example)
        default_composition = {
            "Nitrogen": 0.021844,
            "CarbonDioxide": 0.000156,
            "Methane": 0.963636,
            "Ethane": 0.012160,
            "Propane": 0.001440,
            "IsoButane": 0.000175,
            "n-Butane": 0.000163,
            "Isopentane": 0.000066,
            "n-Pentane": 0.000020,
            "Neopentane": 0.0,
            "n-Hexane": 0.000035,
            "n-Heptane": 0.0,
            "n-Octane": 0.0,
            "n-Nonane": 0.0,
            "n-Decane": 0.0,
        }
        
        self.composition = initial_composition if initial_composition else default_composition
        self.input_fields = {}
        
        self.init_ui()
    
    def apply_dark_theme(self):
        """Apply dark theme matching main GUI - solid, no transparency."""
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                color: #dcdcdc;
            }
            QGroupBox {
                background-color: #2a2a2a;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: bold;
                color: #dcdcdc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 2px 5px;
                color: #dcdcdc;
            }
            QLabel {
                color: #dcdcdc;
                background-color: transparent;
            }
            QDoubleSpinBox {
                background-color: #3a3a3a;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px;
                color: #ffffff;
                font-size: 9pt;
            }
            QDoubleSpinBox:focus {
                border: 1px solid #0078d4;
                background-color: #4a4a4a;
            }
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
                background-color: #505050;
                border: 1px solid #666666;
                width: 16px;
            }
            QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
                background-color: #606060;
            }
            QDoubleSpinBox::up-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-bottom: 6px solid #dcdcdc;
                width: 0px;
                height: 0px;
            }
            QDoubleSpinBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 6px solid #dcdcdc;
                width: 0px;
                height: 0px;
            }
            QPushButton {
                background-color: #4a4a4a;
                border: 1px solid #666666;
                border-radius: 4px;
                padding: 6px 12px;
                min-height: 28px;
                color: #ffffff;
                font-weight: bold;
                font-size: 10pt;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #3a3a3a;
            }
            QScrollArea {
                background-color: #2a2a2a;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
            }
            QScrollArea > QWidget > QWidget {
                background-color: #2a2a2a;
            }
            QScrollBar:vertical {
                background-color: #2a2a2a;
                width: 14px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: #555555;
                border-radius: 7px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #666666;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
        """)
    
    def init_ui(self):
        """Initialize the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)
        
        # Title
        title = QLabel("Gas Composition Editor")
        title.setStyleSheet("font-size: 16pt; font-weight: bold; color: #ffffff;")
        layout.addWidget(title)
        
        # Info label
        info = QLabel("💡 Enter mole fractions (sum ≤ 1.0). Values will be normalized automatically.")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Main groupbox for composition
        comp_group = QGroupBox("Component Mole Fractions")
        comp_layout = QVBoxLayout()
        comp_layout.setSpacing(10)
        comp_layout.setContentsMargins(15, 15, 15, 15)
        
        # Scroll area for components
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setSpacing(8)
        scroll_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create spinbox for each component
        for component in self.components:
            row_layout = QHBoxLayout()
            
            label = QLabel(f"{component}:")
            label.setMinimumWidth(150)
            label.setStyleSheet("color: #dcdcdc; font-size: 10pt;")
            row_layout.addWidget(label)
            
            # Use QDoubleSpinBox instead of QLineEdit
            spinbox = QDoubleSpinBox()
            spinbox.setMinimum(0.0)
            spinbox.setMaximum(1.0)
            spinbox.setDecimals(8)  # High precision
            spinbox.setSingleStep(0.001)
            spinbox.setFixedWidth(150)
            
            # Disable scientific notation - use fixed decimal notation
            spinbox.setDecimals(8)
            
            # Set initial value if available
            if component in self.composition:
                spinbox.setValue(self.composition[component])
            else:
                spinbox.setValue(0.0)
            
            # Connect to sum update
            spinbox.valueChanged.connect(self.update_sum)
            
            row_layout.addWidget(spinbox)
            row_layout.addStretch()
            
            scroll_layout.addLayout(row_layout)
            self.input_fields[component] = spinbox
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        comp_layout.addWidget(scroll)
        comp_group.setLayout(comp_layout)
        layout.addWidget(comp_group)
        
        # Sum validation groupbox
        sum_group = QGroupBox("Validation")
        sum_layout = QVBoxLayout()
        sum_layout.setContentsMargins(15, 15, 15, 15)
        
        self.sum_label = QLabel("Sum: 0.000000")
        self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ffaa00;")
        sum_layout.addWidget(self.sum_label)
        
        sum_group.setLayout(sum_layout)
        layout.addWidget(sum_group)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.validate_btn = QPushButton("✓ Validate & Save")
        self.validate_btn.clicked.connect(self.validate_and_save)
        self.validate_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7a2d;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
        """)
        
        cancel_btn = QPushButton("✗ Cancel")
        cancel_btn.clicked.connect(self.close)
        
        button_layout.addWidget(self.validate_btn)
        button_layout.addWidget(cancel_btn)
        button_layout.addStretch()
        
        layout.addLayout(button_layout)
        
        # Initial sum update
        self.update_sum()
    
    def update_sum(self):
        """Update the sum of all mole fractions."""
        total = 0.0
        for spinbox in self.input_fields.values():
            total += spinbox.value()
        
        self.sum_label.setText(f"Sum: {total:.8f}")
        
        # Color code the sum
        if 0.0 < total <= 1.0:
            # Valid range - green
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #00ff00;")
        elif total == 0.0:
            # Empty - orange
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ffaa00;")
        else:
            # Invalid (> 1.0) - red
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ff0000;")
    
    def validate_and_save(self):
        """Validate composition and save (will be normalized later)."""
        composition = {}
        total = 0.0
        
        for component, spinbox in self.input_fields.items():
            value = spinbox.value()
            if value > 0:
                composition[component] = value
                total += value
        
        if total > 1.0:
            QMessageBox.warning(self, "Invalid Composition", 
                              f"Sum of mole fractions cannot exceed 1.0\nCurrent sum: {total:.8f}")
            return
        
        if total == 0.0 or not composition:
            QMessageBox.warning(self, "Empty Composition", 
                              "Please enter at least one component with a non-zero value")
            return
        
        # Store composition (will be normalized before use)
        self.composition = composition
        self.accept()  # Use accept() instead of close() for QDialog
    
    def get_composition(self):
        """Return the validated composition."""
        return self.composition


# NumpyEncoder imported from utils at the top of this file


class PipelineSimulatorGUI(QMainWindow):
    """Main GUI window for pipeline simulator."""
    
    def __init__(self):
        super().__init__()
        self.results = None
        self.simulation_thread = None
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
        
        # Left panel: Input controls
        left_panel = self.create_input_panel()
        splitter.addWidget(left_panel)
        
        # Right panel: Output display
        right_panel = self.create_output_panel()
        splitter.addWidget(right_panel)
        
        # Set initial sizes (60% inputs, 40% output)
        splitter.setSizes([840, 560])
        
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
        
        # Set stylesheet for additional styling
        self.setStyleSheet("""
            QGroupBox {
                border: 1px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px;
            }
            QPushButton {
                background-color: #4a4a4a;
                border: 1px solid #666;
                border-radius: 4px;
                padding: 6px 12px;
                min-height: 25px;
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
                background-color: #3a3a3a;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 4px;
                min-height: 20px;
            }
            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border: 1px solid #2a82da;
            }
            QTextEdit {
                background-color: #2a2a2a;
                border: 1px solid #555;
                border-radius: 3px;
            }
            QTableWidget {
                background-color: #3a3a3a;
                alternate-background-color: #404040;
                gridline-color: #555;
            }
            QHeaderView::section {
                background-color: #4a4a4a;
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
                background-color: #3a3a3a;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 4px;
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
            base_dir = os.path.dirname(os.path.abspath(__file__))
            if subfolder:
                return os.path.join(base_dir, subfolder)
            return base_dir
        except Exception:
            # Fallback to current working directory
            if subfolder:
                return os.path.join(os.getcwd(), subfolder)
            return os.getcwd()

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
            base_height_px = 150  # slightly smaller to reduce header height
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



    def create_fluid_tab(self):
        """Create fluid configuration tab with PVT file upload and plot viewer."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)  # Add margins
        layout.setSpacing(15)  # Add spacing between groups
        
        group = QGroupBox("Fluid Properties")
        form_layout = QVBoxLayout()
        
        # PVT Lookup file (MOVED TO TOP)
        pvt_group = QGroupBox("Gas Property Lookup Table (NPZ)")
        pvt_layout = QVBoxLayout()
        
        file_btn_layout = QHBoxLayout()
        file_btn_layout.setSpacing(15)  # Add spacing between buttons
        self.pvt_file_btn = QPushButton("📁  Load PVT Lookup NPZ")
        self.pvt_file_btn.clicked.connect(self.load_pvt_file)
        self.pvt_file_btn.setToolTip("Load pre-computed gas properties from NPZ file")
        
        self.pvt_file_label = QLabel("No file loaded")
        self.pvt_file_label.setStyleSheet("color: #aaa; font-style: italic;")
        
        file_btn_layout.addWidget(self.pvt_file_btn)
        file_btn_layout.addWidget(self.pvt_file_label)
        file_btn_layout.addStretch()
        
        pvt_layout.addSpacing(10)
        pvt_layout.addLayout(file_btn_layout)
        pvt_layout.addSpacing(10)
        
        # Info label
        pvt_info = QLabel("⚠️     Required: NPZ file generated by PVT_lookup.py")
        pvt_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        pvt_layout.addWidget(pvt_info)
        
        pvt_group.setLayout(pvt_layout)
        form_layout.addWidget(pvt_group)
        
        # Composition section (for generating new PVT tables)
        comp_group = QGroupBox("Gas Composition")
        comp_layout = QVBoxLayout()
        
        comp_btn_layout = QHBoxLayout()
        comp_btn_layout.setSpacing(15)
        
        self.composition_btn = QPushButton("🧪  Define Gas Composition")
        self.composition_btn.clicked.connect(self.open_composition_dialog)
        self.composition_btn.setToolTip("Open dialog to input mole fractions for each component")
        
        self.composition_label = QLabel("No composition defined")
        self.composition_label.setStyleSheet("color: #aaa; font-style: italic;")
        
        comp_btn_layout.addWidget(self.composition_btn)
        comp_btn_layout.addWidget(self.composition_label)
        comp_btn_layout.addStretch()
        
        comp_layout.addLayout(comp_btn_layout)
        
        comp_info = QLabel("⚠️     Define composition to generate new PVT table")
        comp_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        comp_layout.addWidget(comp_info)
        
        comp_group.setLayout(comp_layout)
        form_layout.addWidget(comp_group)
        
        # PVT Plot Viewer
        pvt_plot_group = QGroupBox("View PVT Property Plots")
        pvt_plot_layout = QVBoxLayout()
        
        # Dropdown for plot selection
        plot_select_layout = QHBoxLayout()
        plot_select_layout.addWidget(QLabel("Select Property:"))
        self.pvt_plot_combo = QComboBox()
        self.pvt_plot_combo.addItems([
            "Density (3D Surface)",
            "Density (Contour)",
            "Viscosity (3D Surface)",
            "Viscosity (Contour)",
            "drho/dP (3D Surface)",
            "drho/dP (Contour)",
            "Compressibility Factor (3D Surface)",
            "Compressibility Factor (Contour)"
        ])
        self.pvt_plot_combo.setToolTip("Select which PVT property to view")
        plot_select_layout.addWidget(self.pvt_plot_combo)
        pvt_plot_layout.addLayout(plot_select_layout)
        
        # Button to view plot
        self.pvt_view_btn = QPushButton("🔍  View Selected Gas Property")
        self.pvt_view_btn.clicked.connect(self.view_pvt_plot)
        self.pvt_view_btn.setEnabled(False)
        self.pvt_view_btn.setToolTip("Open selected plot in browser")
        
        pvt_plot_layout.addSpacing(10)
        pvt_plot_layout.addWidget(self.pvt_view_btn)
        pvt_plot_layout.addSpacing(10)
        
        pvt_plot_info = QLabel("💡     Plots are HTML files generated by PVT_lookup.py in lookup_tables/")
        pvt_plot_info.setStyleSheet("color: #88ccff; font-size: 9pt;")
        pvt_plot_layout.addWidget(pvt_plot_info)
        
        pvt_plot_group.setLayout(pvt_plot_layout)
        form_layout.addWidget(pvt_plot_group)
        
        # PVT Generator
        pvt_gen_group = QGroupBox("Generate PVT Lookup Table")
        pvt_gen_layout = QVBoxLayout()
        
        # Generation parameters
        gen_form = QVBoxLayout()
        
        # Pressure range
        p_range_layout = QHBoxLayout()
        p_range_layout.setSpacing(15)
        p_label = QLabel("P Range (bar):")
        p_label.setMinimumWidth(200)  # Match new standard
        p_range_layout.addWidget(p_label)
        
        self.pvt_p_min = QLineEdit("1")
        self.pvt_p_min.setToolTip("Minimum pressure (bar)")
        self.pvt_p_min.setFixedWidth(90)
        self.pvt_p_min.setAlignment(Qt.AlignmentFlag.AlignRight)  # Anchor to right
        p_range_layout.addWidget(self.pvt_p_min)
        
        to_label1 = QLabel("to")
        to_label1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        p_range_layout.addWidget(to_label1)
        
        self.pvt_p_max = QLineEdit("100")
        self.pvt_p_max.setToolTip("Maximum pressure (bar)")
        self.pvt_p_max.setFixedWidth(90)
        self.pvt_p_max.setAlignment(Qt.AlignmentFlag.AlignRight)
        p_range_layout.addWidget(self.pvt_p_max)
        
        grid_label1 = QLabel("Grid:")
        grid_label1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        p_range_layout.addWidget(grid_label1)
        
        self.pvt_p_points = QLineEdit("50")
        self.pvt_p_points.setToolTip("Number of pressure points")
        self.pvt_p_points.setFixedWidth(90)
        self.pvt_p_points.setAlignment(Qt.AlignmentFlag.AlignRight)
        p_range_layout.addWidget(self.pvt_p_points)
        
        p_range_layout.addStretch()
        gen_form.addLayout(p_range_layout)
        
        # Temperature range
        t_range_layout = QHBoxLayout()
        t_range_layout.setSpacing(15)
        t_label = QLabel("T Range (K):")
        t_label.setMinimumWidth(200)  # Match new standard
        t_range_layout.addWidget(t_label)
        
        self.pvt_t_min = QLineEdit("273")
        self.pvt_t_min.setToolTip("Minimum temperature (K)")
        self.pvt_t_min.setFixedWidth(90)
        self.pvt_t_min.setAlignment(Qt.AlignmentFlag.AlignRight)  # Anchor to right
        t_range_layout.addWidget(self.pvt_t_min)
        
        to_label2 = QLabel("to")
        to_label2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t_range_layout.addWidget(to_label2)
        
        self.pvt_t_max = QLineEdit("350")
        self.pvt_t_max.setToolTip("Maximum temperature (K)")
        self.pvt_t_max.setFixedWidth(90)
        self.pvt_t_max.setAlignment(Qt.AlignmentFlag.AlignRight)
        t_range_layout.addWidget(self.pvt_t_max)
        
        grid_label2 = QLabel("Grid:")
        grid_label2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t_range_layout.addWidget(grid_label2)
        
        self.pvt_t_points = QLineEdit("30")
        self.pvt_t_points.setToolTip("Number of temperature points")
        self.pvt_t_points.setFixedWidth(90)
        self.pvt_t_points.setAlignment(Qt.AlignmentFlag.AlignRight)
        t_range_layout.addWidget(self.pvt_t_points)
        
        t_range_layout.addStretch()
        gen_form.addLayout(t_range_layout)
        
        pvt_gen_layout.addLayout(gen_form)
        
        # Add spacing before button
        pvt_gen_layout.addSpacing(15)
        
        # Generate button (styled to match Results tab buttons)
        self.pvt_generate_btn = QPushButton("⚙️  Generate PVT Gas Properties")
        self.pvt_generate_btn.clicked.connect(self.generate_pvt_lookup)
        self.pvt_generate_btn.setToolTip("Generate NPZ file and HTML plots for the defined composition")
        self.pvt_generate_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7a2d;
                font-weight: bold;
                font-size: 11pt;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
            QPushButton:disabled {
                background-color: #2a4a2a;
                color: #888888;
            }
        """)
        pvt_gen_layout.addWidget(self.pvt_generate_btn)
        
        # Add spacing after button
        pvt_gen_layout.addSpacing(15)
        
        pvt_gen_info = QLabel("💡     Will create NPZ file and HTML plots in lookup_tables/")
        pvt_gen_info.setStyleSheet("color: #88ccff; font-size: 9pt;")
        pvt_gen_layout.addWidget(pvt_gen_info)
        
        pvt_gen_group.setLayout(pvt_gen_layout)
        form_layout.addWidget(pvt_gen_group)
        
        # Initialize variables
        self.pvt_file_path = None
        self.pvt_plot_dir = None
        self.loaded_fluid_name = None  # Store fluid name from loaded NPZ
        self.loaded_mixture_name = None  # Store mixture name from loaded NPZ
        
        # Initialize with default composition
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
            "Neopentane": 0.0,
            "n-Hexane": 0.000035,
            "n-Heptane": 0.0,
            "n-Octane": 0.0,
            "n-Nonane": 0.0,
            "n-Decane": 0.0,
        }
        
        # Update composition label to show default
        top_components = sorted(self.gas_composition.items(), key=lambda x: x[1], reverse=True)[:3]
        comp_str = ", ".join([f"{comp}: {frac:.1%}" for comp, frac in top_components])
        self.composition_label.setText(f"✓ {comp_str} (default)")
        self.composition_label.setStyleSheet("color: #88ccff; font-weight: bold;")
        
        group.setLayout(form_layout)
        layout.addWidget(group)
        layout.addStretch()
        
        return widget



        










    def create_simulation_tab(self):
        """Create simulation settings tab (Merged with Initial Steady State Conditions)."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)  # Add margins
        layout.setSpacing(15)  # Add spacing between groups
        
        # 1. Initial Steady State Conditions (formerly Operating Conditions)
        op_group = QGroupBox("Initial Steady State Conditions")
        op_form_layout = QVBoxLayout()

        # Mass flow (initial guess)
        self.mass_flow_input = self.create_input_row(
            "Mass Flow (kg/s):", 160.0, 0.1, 1000.0, 2,
            "Initial guess for steady-state mass flow"
        )
        op_form_layout.addLayout(self.mass_flow_input['layout'])

        # Inlet pressure (barg)
        self.p_inlet_input = self.create_input_row(
            "Inlet Pressure (barg):", 69.0, -50.0, 200.0, 2,
            "Inlet pressure (gauge) in bar. Will be converted to absolute Pa when running the sim."
        )
        op_form_layout.addLayout(self.p_inlet_input['layout'])

        # Outlet pressure (barg)
        self.p_outlet_input = self.create_input_row(
            "Outlet Pressure (barg):", 62.0, -50.0, 200.0, 2,
            "Outlet pressure (gauge) in bar. Will be converted to absolute Pa when running the sim."
        )
        op_form_layout.addLayout(self.p_outlet_input['layout'])

        # Initial Inlet Temperature (°C)
        self.t_inlet_input = self.create_input_row(
            "Initial Inlet Temp (°C):", 25.0, -100.0, 500.0, 2,
            "Inlet temperature at t=0 in °C. Will be converted to K when running the sim."
        )
        op_form_layout.addLayout(self.t_inlet_input['layout'])

        # Initial Outlet Temperature (°C)
        self.t_outlet_input = self.create_input_row(
            "Initial Outlet Temp (°C):", 15.0, -100.0, 500.0, 2,
            "Outlet temperature at t=0 in °C. Will be converted to K when running the sim."
        )
        op_form_layout.addLayout(self.t_outlet_input['layout'])

        op_group.setLayout(op_form_layout)
        layout.addWidget(op_group)

        # 2. Time settings group
        time_group = QGroupBox("Time Settings")
        time_layout = QVBoxLayout()
        
        # Simulation start date/time - use consistent layout with other inputs
        start_layout = QHBoxLayout()
        start_layout.setSpacing(15)  # Match spacing of other inputs
        start_label = QLabel("Simulation Start Date/Time:")
        start_label.setMinimumWidth(200)  # Match width of other labels
        start_label.setStyleSheet("color: #ffffff;")
        self.start_datetime = QDateTimeEdit()
        self.start_datetime.setDateTime(QDateTime.currentDateTime())
        self.start_datetime.setCalendarPopup(True)
        self.start_datetime.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.start_datetime.setToolTip("Starting date and time for the simulation")
        self.start_datetime.dateTimeChanged.connect(self.on_datetime_changed)
        self.start_datetime.setFixedWidth(150)  # Match spinbox width
        self.start_datetime.setAlignment(Qt.AlignmentFlag.AlignRight)  # Match spinbox alignment
        start_layout.addWidget(start_label)
        start_layout.addWidget(self.start_datetime)
        start_layout.addStretch()  # Push to left like other inputs
        time_layout.addLayout(start_layout)
        
        # Simulation end date/time - use consistent layout
        end_layout = QHBoxLayout()
        end_layout.setSpacing(15)  # Match spacing of other inputs
        end_label = QLabel("Simulation End Date/Time:")
        end_label.setMinimumWidth(200)  # Match width of other labels
        end_label.setStyleSheet("color: #ffffff;")
        self.end_datetime = QDateTimeEdit()
        # Default: 9 hours from now
        default_end = QDateTime.currentDateTime().addSecs(9 * 3600)
        self.end_datetime.setDateTime(default_end)
        self.end_datetime.setCalendarPopup(True)
        self.end_datetime.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.end_datetime.setToolTip("Ending date and time for the simulation")
        self.end_datetime.dateTimeChanged.connect(self.on_datetime_changed)
        self.end_datetime.setFixedWidth(150)  # Match spinbox width
        self.end_datetime.setAlignment(Qt.AlignmentFlag.AlignRight)  # Match spinbox alignment
        end_layout.addWidget(end_label)
        end_layout.addWidget(self.end_datetime)
        end_layout.addStretch()  # Push to left like other inputs
        time_layout.addLayout(end_layout)
        
        # Display total simulation time - calculate initial value
        initial_duration = 9.0  # Default 9 hours
        self.simulation_duration_label = QLabel(f"Total Duration: {initial_duration:.2f} hours")
        self.simulation_duration_label.setStyleSheet("color: #00ff00; font-weight: bold; padding: 5px;")
        self.simulation_duration_label.setToolTip("Total simulation duration calculated from start and end date/time")
        time_layout.addWidget(self.simulation_duration_label)
        
        # Update duration label immediately
        self.on_datetime_changed()
        
        self.max_step_input = self.create_input_row(
            "Max Time Step (s):", 120.0, 1.0, 3600.0, 1,
            "Maximum time step for ODE solver"
        )
        time_layout.addLayout(self.max_step_input['layout'])
        
        time_group.setLayout(time_layout)
        layout.addWidget(time_group)
        
        # 3. Safety & Simulation Limits (New Section)
        safety_group = QGroupBox("Safety & Simulation Limits")
        safety_layout = QVBoxLayout()

        # Outlet Min Trip Pressure (formerly HRM Trip Pressure)
        self.hrm_trip_pressure_input = self.create_input_row(
            "Outlet Min Trip Pressure (barg):", 40.0, 0.0, 200.0, 2,
            "Minimum pressure allowed at outlet before HRM trip occurs (gauge pressure in bar)"
        )
        safety_layout.addLayout(self.hrm_trip_pressure_input['layout'])
        
        safety_group.setLayout(safety_layout)
        layout.addWidget(safety_group)

        # 4. Tolerance settings group
        tol_group = QGroupBox("Solver Tolerances")
        tol_layout = QVBoxLayout()
        
        # Create tolerance inputs using helper for consistent styling
        rtol_row = self.create_input_row(
            "Relative Tolerance:", 1e-5, 1e-8, 1e-2, 8,
            "Relative tolerance for ODE solver"
        )
        self.rtol_input = rtol_row['spinbox']
        self.rtol_input.setSingleStep(1e-6)
        tol_layout.addLayout(rtol_row['layout'])
        
        atol_row = self.create_input_row(
            "Absolute Tolerance:", 1e-5, 1e-8, 1e-2, 8,
            "Absolute tolerance for ODE solver"
        )
        self.atol_input = atol_row['spinbox']
        self.atol_input.setSingleStep(1e-6)
        tol_layout.addLayout(atol_row['layout'])
        
        tol_group.setLayout(tol_layout)
        layout.addWidget(tol_group)
        
        # 5. Optimization settings group
        opt_group = QGroupBox("Performance Optimizations")
        opt_layout = QVBoxLayout()
        
        self.use_cache_check = QCheckBox("Use LRU Cache for Friction Factor")
        self.use_cache_check.setChecked(True)
        self.use_cache_check.setToolTip("Cache friction factor calculations (faster)")
        opt_layout.addWidget(self.use_cache_check)
        
        opt_group.setLayout(opt_layout)
        layout.addWidget(opt_group)
        
        layout.addStretch()
        return widget
    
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

    def create_steady_state_matching_tab(self):
        """Create steady state matching tab for optimizing roughness."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        info = QLabel("💡 Enter multiple historical steady state operating conditions.\n"
                      "The model will find the pipe roughness that minimizes the error between predicted and measured outlet pressures.")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        data_group = QGroupBox("Steady State Operating Data")
        data_layout = QVBoxLayout()
        
        # Data table
        self.ss_matching_table = QTableWidget(1, 5)
        self.ss_matching_table.setHorizontalHeaderLabels([
            "Mass Flow (kg/s)", "Inlet Pressure (barg)", "Outlet Pressure (barg)", 
            "Inlet Temp (°C)", "Outlet Temp (°C)"
        ])
        self.ss_matching_table.verticalHeader().setVisible(False)
        self.ss_matching_table.setMinimumHeight(200)
        self.ss_matching_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        # Initialize with sample data
        sample_data = [
            [114.0, 70.05, 67.77, 46.0, 17.86],
        ]
        for i, row in enumerate(sample_data):
            for j, val in enumerate(row):
                self.ss_matching_table.setItem(i, j, QTableWidgetItem(str(val)))
                
        data_layout.addWidget(self.ss_matching_table)
        
        # Table control buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(15)
        
        self.ss_add_btn = QPushButton("➕  Add Row")
        self.ss_add_btn.clicked.connect(lambda: self.add_table_row(self.ss_matching_table))
        
        self.ss_remove_btn = QPushButton("➖  Remove Row")
        self.ss_remove_btn.clicked.connect(lambda: self.remove_table_row(self.ss_matching_table))
        
        self.ss_clear_btn = QPushButton("🗑️  Clear All")
        self.ss_clear_btn.clicked.connect(lambda: self.clear_table(self.ss_matching_table))
        
        btn_layout.addWidget(self.ss_add_btn)
        btn_layout.addWidget(self.ss_remove_btn)
        btn_layout.addWidget(self.ss_clear_btn)
        btn_layout.addStretch()
        
        data_layout.addLayout(btn_layout)
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Results & Execution group
        exec_group = QGroupBox("Optimization Settings & Execution")
        exec_layout = QVBoxLayout()
        
        # Optimization settings
        settings_layout = QHBoxLayout()
        
        # Lower bound
        settings_layout.addWidget(QLabel("Lower Bound (mm):"))
        self.ss_lower_bound = QDoubleSpinBox()
        self.ss_lower_bound.setRange(0.0001, 100.0)
        self.ss_lower_bound.setDecimals(4)
        self.ss_lower_bound.setValue(0.04)
        settings_layout.addWidget(self.ss_lower_bound)
        
        # Upper bound
        settings_layout.addWidget(QLabel("Upper Bound (mm):"))
        self.ss_upper_bound = QDoubleSpinBox()
        self.ss_upper_bound.setRange(0.0001, 100.0)
        self.ss_upper_bound.setDecimals(4)
        self.ss_upper_bound.setValue(0.08)
        settings_layout.addWidget(self.ss_upper_bound)
        
        # Max iter
        settings_layout.addWidget(QLabel("Max Iter:"))
        self.ss_maxiter = QSpinBox()
        self.ss_maxiter.setRange(10, 10000)
        self.ss_maxiter.setValue(50)
        settings_layout.addWidget(self.ss_maxiter)
        
        # Solver tolerance
        settings_layout.addWidget(QLabel("Tolerance:"))
        self.ss_xatol = QDoubleSpinBox()
        self.ss_xatol.setRange(1e-9, 1e-2)
        self.ss_xatol.setDecimals(8)
        self.ss_xatol.setValue(1e-6)
        self.ss_xatol.setToolTip("Absolute tolerance in roughness (meters) for convergence")
        settings_layout.addWidget(self.ss_xatol)
        
        exec_layout.addLayout(settings_layout)
        
        exec_layout.addSpacing(15)
        
        self.ss_run_btn = QPushButton("⚙️ Calculate Optimal Roughness")
        self.ss_run_btn.setStyleSheet("""
            QPushButton { background-color: #2d7a2d; font-weight: bold; font-size: 11pt; padding: 10px; }
            QPushButton:hover { background-color: #3a9a3a; }
            QPushButton:disabled { background-color: #2a4a2a; color: #888888; }
        """)
        self.ss_run_btn.clicked.connect(self.run_steady_state_matching)
        exec_layout.addWidget(self.ss_run_btn)
        
        # Status and results labels
        self.ss_status_label = QLabel("Ready")
        self.ss_status_label.setStyleSheet("color: #dcdcdc; font-style: italic;")
        exec_layout.addWidget(self.ss_status_label)
        
        res_layout = QHBoxLayout()
        
        self.ss_result_roughness = QLabel("")
        self.ss_result_roughness.setStyleSheet("font-size: 11pt; font-weight: bold; color: #00ff00;")
        self.ss_result_roughness.hide()
        res_layout.addWidget(self.ss_result_roughness)
        
        self.ss_result_error = QLabel("")
        self.ss_result_error.setStyleSheet("font-size: 11pt; color: #00ff00;")
        self.ss_result_error.hide()
        res_layout.addWidget(self.ss_result_error)
        
        res_layout.addStretch()
        exec_layout.addLayout(res_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        layout.addStretch()
        
        return widget

    def run_steady_state_matching(self):
        """Extract data and run optimization thread."""
        # Parse data
        data_rows = []
        for row in range(self.ss_matching_table.rowCount()):
            try:
                flow = float(self.ss_matching_table.item(row, 0).text())
                p_in = float(self.ss_matching_table.item(row, 1).text())
                p_out = float(self.ss_matching_table.item(row, 2).text())
                T_in = float(self.ss_matching_table.item(row, 3).text())
                T_out = float(self.ss_matching_table.item(row, 4).text())
                data_rows.append({
                    'flow': flow, 'p_in': p_in, 'p_out': p_out, 
                    'T_in': T_in, 'T_out': T_out
                })
            except (ValueError, AttributeError):
                continue # Skip empty or invalid rows
                
        if not data_rows:
            QMessageBox.warning(self, "Invalid Data", "Please enter at least one valid row of data.")
            return
        
        # Input validation
        warnings = []
        for i, row in enumerate(data_rows):
            if row['flow'] <= 0:
                warnings.append(f"Row {i+1}: Mass flow must be positive (got {row['flow']})")
            if row['p_in'] <= row['p_out']:
                warnings.append(f"Row {i+1}: Inlet pressure ({row['p_in']:.2f}) must be greater than outlet pressure ({row['p_out']:.2f})")
            T_in_K = row['T_in'] + 273.15
            T_out_K = row['T_out'] + 273.15
            if T_in_K < 293 or T_in_K > 323:
                warnings.append(f"Row {i+1}: Inlet temp {row['T_in']:.1f}°C ({T_in_K:.0f} K) outside PVT range [293-323 K]")
            if T_out_K < 293 or T_out_K > 323:
                warnings.append(f"Row {i+1}: Outlet temp {row['T_out']:.1f}°C ({T_out_K:.0f} K) outside PVT range [293-323 K]")
        
        if warnings:
            msg = "Data validation warnings:\n\n" + "\n".join(warnings) + "\n\nProceed anyway?"
            reply = QMessageBox.warning(self, "Data Validation", msg, 
                                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.No:
                return
            
        # Get config
        try:
            config = self.get_config_dict()
        except ValueError as e:
            QMessageBox.critical(self, "Configuration Error", str(e))
            return
            
        opt_settings = {
            'lower_bound_m': self.ss_lower_bound.value() / 1000.0,
            'upper_bound_m': self.ss_upper_bound.value() / 1000.0,
            'maxiter': self.ss_maxiter.value(),
            'xatol': self.ss_xatol.value()
        }
        
        if opt_settings['lower_bound_m'] >= opt_settings['upper_bound_m']:
            QMessageBox.warning(self, "Invalid Bounds", "Lower bound must be strictly less than upper bound.")
            return

        # UI updates
        self.ss_run_btn.setEnabled(False)
        self.ss_status_label.setText("Starting optimization...")
        self.ss_status_label.setStyleSheet("color: #ffaa00;")
        self.ss_result_roughness.hide()
        self.ss_result_error.hide()
        
        self.ss_thread = SteadyStateMatchingThread(data_rows, config, opt_settings)
        self.ss_thread.progress.connect(lambda msg: self.ss_status_label.setText(msg))
        self.ss_thread.debug_log.connect(lambda msg: self.output_text.append(msg))
        self.ss_thread.finished.connect(self.on_ss_optimization_finished)
        self.ss_thread.error.connect(self.on_ss_optimization_error)
        self.ss_thread.start()
        
    def on_ss_optimization_finished(self, results):
        self.ss_run_btn.setEnabled(True)
        if results['success']:
            r_mm = results['optimal_roughness_mm']
            self.ss_status_label.setText("Optimization completed successfully!")
            self.ss_status_label.setStyleSheet("color: #00ff00;")
            self.ss_result_roughness.setText(f"Optimal Roughness: {r_mm:.4f} mm")
            self.ss_result_error.setText(f"Mean Flow Error: {results['mae_mf']:.3f} kg/s")
            self.ss_result_roughness.show()
            self.ss_result_error.show()
            
            # Store results for export
            self.ss_matching_results = {
                'optimal_roughness_mm': r_mm,
                'mae_mf': results['mae_mf']
            }
            
            # Auto-update the pipeline config tab roughness
            self.roughness_input['spinbox'].setValue(r_mm)
            
            # Show a green label indicating an update occurred
            if not hasattr(self, 'roughness_updated_label'):
                self.roughness_updated_label = QLabel(" (Automatically Updated by Matching Tab)")
                self.roughness_updated_label.setStyleSheet("color: #00ff00; font-weight: bold; font-style: italic;")
                self.roughness_input['layout'].addWidget(self.roughness_updated_label)
            else:
                self.roughness_updated_label.show()
        else:
            self.ss_status_label.setText("Optimization failed.")
            self.ss_status_label.setStyleSheet("color: #ff0000;")
            
    def on_ss_optimization_error(self, err_msg):
        self.ss_run_btn.setEnabled(True)
        self.ss_status_label.setText("Optimization error encountered.")
        self.ss_status_label.setStyleSheet("color: #ff0000;")
        QMessageBox.critical(self, "Optimization Error", err_msg)


    def create_transient_matching_tab(self):
        """Create transient matching tab for calibrated k_c(t) and inlet drift against theoretical linepack."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        info = QLabel("💡 Upload transient DCS data to calibrate k_c(t) and inlet drift against theoretical linepack (Calibrated model).")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Data Input Group
        data_group = QGroupBox("DCS Data Input")
        data_layout = QVBoxLayout()
        
        # Add table first
        # Preview Table
        self.tm_table = QTableWidget(0, 7)
        self.tm_table.setHorizontalHeaderLabels([
            "DATE", "INLET Mass Flow (kg/s)", "INLET Pressure (barg)", "INLET Temp (°C)", 
            "OUTLET Mass Flow (kg/s)", "OUTLET Pressure (barg)", "OUTLET Temp (°C)"
        ])
        self.tm_table.verticalHeader().setVisible(False)
        self.tm_table.setMinimumHeight(150)
        self.tm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tm_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        data_layout.addWidget(self.tm_table)
        
        data_layout.addSpacing(10)
        
        # Move buttons and status below table
        file_btn_layout = QHBoxLayout()
        self.tm_load_csv_btn = QPushButton("📂 Load DCS CSV")
        self.tm_load_csv_btn.clicked.connect(self.load_transient_csv)
        self.tm_clear_data_btn = QPushButton("🗑️ Clear Data")
        self.tm_clear_data_btn.clicked.connect(self.clear_transient_data)
        
        self.tm_status_label = QLabel("Status: No data loaded")
        self.tm_status_label.setStyleSheet("color: #aaa; font-style: italic;")
        
        file_btn_layout.addWidget(self.tm_load_csv_btn)
        file_btn_layout.addWidget(self.tm_clear_data_btn)
        file_btn_layout.addStretch()
        data_layout.addLayout(file_btn_layout)
        
        data_layout.addSpacing(5)
        
        status_layout = QHBoxLayout()
        status_layout.addWidget(self.tm_status_label)
        
        self.tm_data_summary = QLabel("")
        self.tm_data_summary.setStyleSheet("color: #00ff00; font-size: 9pt;")
        status_layout.addWidget(self.tm_data_summary)
        status_layout.addStretch()
        data_layout.addLayout(status_layout)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Execution & Results
        exec_group = QGroupBox("Execution & Results")
        exec_layout = QVBoxLayout()
        
        exec_layout.addSpacing(15)
        
        self.tm_run_btn = QPushButton("⚙️ Run Calibration")
        self.tm_run_btn.setStyleSheet("""
            QPushButton { background-color: #2d7a2d; font-weight: bold; font-size: 11pt; padding: 10px; }
            QPushButton:hover { background-color: #3a9a3a; }
            QPushButton:disabled { background-color: #2a4a2a; color: #888888; }
        """)
        self.tm_run_btn.clicked.connect(self.run_transient_matching)
        exec_layout.addWidget(self.tm_run_btn)
        
        self.tm_exec_status = QLabel("Ready")
        self.tm_exec_status.setStyleSheet("color: #dcdcdc; font-style: italic;")
        exec_layout.addWidget(self.tm_exec_status)
        
        exec_layout.addSpacing(15) # Vertical padding after status label
        
        # Results grid: 1 row, 4 columns for full width
        res_grid = QGridLayout()
        res_grid.addWidget(QLabel("Calibrated Model (Capacitance Coefficient K):"), 0, 0)
        self.tm_res_cal = QLabel("")
        res_grid.addWidget(self.tm_res_cal, 0, 1)

        res_grid.addWidget(QLabel("Drift (for inlet correction):"), 0, 2)
        self.tm_res_drift = QLabel("")
        res_grid.addWidget(self.tm_res_drift, 0, 3)
        
        # Make result labels expand to take space
        res_grid.setColumnStretch(1, 1)
        res_grid.setColumnStretch(3, 1)

        exec_layout.addLayout(res_grid)
        
        exec_layout.addSpacing(15)
        
        # Apply logic: checkboxes first, then value field last
        apply_layout = QHBoxLayout()

        self.tm_enable_kc_cb = QCheckBox("Enable Capacitance Coefficient K")
        self.tm_enable_kc_cb.setChecked(False)
        self.tm_enable_kc_cb.stateChanged.connect(self.on_kc_enable_changed)
        apply_layout.addWidget(self.tm_enable_kc_cb)

        self.tm_enable_drift_cb = QCheckBox("Enable inlet drift correction in simulation")
        self.tm_enable_drift_cb.setChecked(False)
        apply_layout.addWidget(self.tm_enable_drift_cb)

        apply_layout.addWidget(QLabel("Capacitance Coefficient K:"))
        self.tm_val_box = QDoubleSpinBox()
        self.tm_val_box.setDecimals(4)
        self.tm_val_box.setRange(0.01, 10.0)
        self.tm_val_box.setValue(1.0)
        self.tm_val_box.setSingleStep(0.01)
        self.tm_val_box.setEnabled(True)
        apply_layout.addWidget(self.tm_val_box)

        exec_layout.addLayout(apply_layout)
        
        exec_layout.addSpacing(15)  # Vertical padding between checkboxes/inputs and buttons
        
        # Plots & Import/Export: Evenly spaced taking full width
        tools_layout = QHBoxLayout()
        self.tm_view_plots_btn = QPushButton("🔍 View Diagnostic Plots")
        self.tm_view_plots_btn.clicked.connect(self.view_kc_plots)
        self.tm_view_plots_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_view_plots_btn, 1) # Adding stretch factor 1
        
        self.tm_export_btn = QPushButton("💾 Export Calibrated Model")
        self.tm_export_btn.clicked.connect(self.export_kc_model)
        self.tm_export_btn.setEnabled(False)
        tools_layout.addWidget(self.tm_export_btn, 1) # Adding stretch factor 1
        
        self.tm_import_btn = QPushButton("📥 Import Calibrated Model")
        self.tm_import_btn.clicked.connect(self.import_kc_model)
        tools_layout.addWidget(self.tm_import_btn, 1) # Adding stretch factor 1
        
        exec_layout.addLayout(tools_layout)
        
        exec_group.setLayout(exec_layout)
        layout.addWidget(exec_group)
        layout.addStretch()
        
        self.transient_df = None
        self.tm_html_path = None
        self.tm_models = None
        self.tm_calibrated_model = None
        
        return widget

    def load_transient_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Load DCS CSV", self.get_repo_path("data"), "CSV Files (*.csv)")
        if not file_path: return
        import pandas as pd
        try:
            df = pd.read_csv(file_path, parse_dates=['DATE'])
            df.columns = df.columns.str.strip()
            req = ["DATE", "INLET Q", "INLET P", "INLET T", "OUTLET Q", "OUTLET P", "OUTLET T"]
            for col in req:
                if col not in df.columns:
                    raise ValueError(f"Missing column: {col}")
                    
            self.transient_df = df
            self.tm_status_label.setText("Status: Data Loaded ✓")
            self.tm_status_label.setStyleSheet("color: #00ff00;")
            self.tm_data_summary.setText(f"Records: {len(df)} | Span: {df['DATE'].iloc[0]} → {df['DATE'].iloc[-1]}")
            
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
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load CSV: {e}")

    def clear_transient_data(self):
        self.transient_df = None
        self.tm_table.setRowCount(0)
        self.tm_status_label.setText("Status: No data loaded")
        self.tm_status_label.setStyleSheet("color: #aaa;")
        self.tm_data_summary.setText("")

    def run_transient_matching(self):
        if self.transient_df is None:
            QMessageBox.warning(self, "No Data", "Please load DCS CSV first.")
            return
        try:
            config = self.get_config_dict()
        except ValueError as e:
            QMessageBox.critical(self, "Config Error", str(e))
            return
        if self.pvt_file_path is None:
            QMessageBox.warning(self, "No PVT File", "Please load a PVT lookup table in the Fluid tab.")
            return

        self.tm_run_btn.setEnabled(False)
        self.tm_exec_status.setText("Running calibration...")
        self.tm_exec_status.setStyleSheet("color: #ffaa00;")

        self.tm_thread = TransientMatchingThread(self.transient_df, config)
        self.tm_thread.progress.connect(lambda msg: self.tm_exec_status.setText(msg))
        self.tm_thread.debug_log.connect(lambda msg: self.output_text.append(msg))
        self.tm_thread.finished.connect(self.on_tm_finished)
        self.tm_thread.error.connect(self.on_tm_error)
        self.tm_thread.start()

    def on_tm_finished(self, res):
        self.tm_run_btn.setEnabled(True)
        self.tm_exec_status.setText("Calibration complete ✓")
        self.tm_exec_status.setStyleSheet("color: #00ff00;")
        self.tm_view_plots_btn.setEnabled(True)
        self.tm_export_btn.setEnabled(True)
        
        self.tm_models = res['models']
        self.tm_html_path = self.tm_models.get('html_path')

        m = self.tm_models['calibrated']
        self.tm_calibrated_model = m

        kc_coeff = m['kc_mean'] if abs(m['kc_mean']) > 0.001 else 1.0
        self.tm_res_cal.setText(
            f"k_c = {kc_coeff:.4f} | R² = {m['r2']:.4f} | RMSE = {m['rmse']/1000:.1f}t"
        )
        self.tm_res_cal.setStyleSheet("color: #00ff00; font-weight: bold;")

        self.tm_res_drift.setText(
            f"b = {m['drift_kg_per_h']:.2f} kg/h | eps_inlet = {m['eps_inlet_kg_per_s']:.4f} kg/s"
        )
        self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")

        # Update capacitance coefficient (k_c) - user can override this value
        kc_mean = float(m['kc_mean'])
        correction = kc_mean if abs(kc_mean) > 0.001 else 1.0
        self.tm_val_box.setValue(correction)

        # Auto-enable drift checkbox after calibration (still user-controlled)
        self.tm_enable_drift_cb.setChecked(True)

    def on_tm_error(self, err):
        self.tm_run_btn.setEnabled(True)
        self.tm_exec_status.setText("Error!")
        self.tm_exec_status.setStyleSheet("color: #ff0000;")
        QMessageBox.critical(self, "Calibration Error", err)

    def update_kc_state(self):
        # Backward compatible no-op (older UI elements removed)
        return

    def on_kc_enable_changed(self, state):
        """Handle k_c correction checkbox state change."""
        if state == 2 and hasattr(self, 'tm_calibrated_model') and self.tm_calibrated_model:
            # Checkbox checked and we have a calibrated model - set k_c
            kc_mean = float(self.tm_calibrated_model.get('kc_mean', 1.0))
            correction = kc_mean if abs(kc_mean) > 0.001 else 1.0
            self.tm_val_box.setValue(correction)

    def view_kc_plots(self):
        if self.tm_html_path and os.path.exists(self.tm_html_path):
            import webbrowser
            webbrowser.open(f"file://{os.path.abspath(self.tm_html_path)}")
        else:
            QMessageBox.warning(self, "Error", "Plot file not found.")

    def export_kc_model(self):
        if not hasattr(self, 'tm_models') or not self.tm_models:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Export Calibrated Model", self.get_repo_path("configs") + "/kc_model.json", "JSON Files (*.json)")
        if not file_path:
            return
        try:
            import json
            m = self.tm_models['calibrated']
            export_data = {
                "version": "2.1",
                "calibrated": {
                    "kc_mean": float(m.get('kc_mean', 1.0)),
                    "drift_kg_per_h": float(m.get('drift_kg_per_h', 0.0)),
                    "eps_inlet_kg_per_s": float(m.get('eps_inlet_kg_per_s', 0.0)),
                    "r2": float(m.get('r2', 0.0)),
                    "rmse": float(m.get('rmse', 0.0)),
                }
            }
            with open(file_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            QMessageBox.information(self, "Export", "Model exported successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def import_kc_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Import Calibrated Model", self.get_repo_path("configs"), "JSON Files (*.json)")
        if not file_path:
            return
        try:
            import json
            with open(file_path, 'r') as f:
                data = json.load(f)

            if 'calibrated' not in data:
                raise ValueError("Invalid model file: missing 'calibrated'")

            m = data['calibrated']
            self.tm_models = {
                'calibrated': {
                    'kc_mean': float(m.get('kc_mean', 1.0)),
                    'drift_kg_per_h': float(m.get('drift_kg_per_h', 0.0)),
                    'eps_inlet_kg_per_s': float(m.get('eps_inlet_kg_per_s', 0.0)),
                    'r2': float(m.get('r2', 0.0)),
                    'rmse': float(m.get('rmse', 0.0)),
                }
            }
            self.tm_calibrated_model = self.tm_models['calibrated']

            mm = self.tm_models['calibrated']
            kc_coeff_import = mm['kc_mean'] if abs(mm['kc_mean']) > 0.001 else 1.0
            self.tm_res_cal.setText(
                f"k_c = {kc_coeff_import:.4f} | R² = {mm['r2']:.4f} | RMSE = {mm['rmse']/1000:.1f}t (Imported)"
            )
            self.tm_res_drift.setText(
                f"b = {mm['drift_kg_per_h']:.2f} kg/h | eps_inlet = {mm['eps_inlet_kg_per_s']:.4f} kg/s (Imported)"
            )
            self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")

            self.tm_export_btn.setEnabled(True)
            # Set capacitance coefficient (k_c) - user can override
            kc_mean_import = float(mm['kc_mean'])
            correction_import = kc_mean_import if abs(kc_mean_import) > 0.001 else 1.0
            self.tm_val_box.setValue(correction_import)
            QMessageBox.information(self, "Import", "Model imported successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", str(e))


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
        
        select_all_btn = QPushButton("✓ Select All")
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

    def create_export_tab(self):
        """Create CSV export tab with modular data selection."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        
        # Info label
        info_label = QLabel("Export simulation data to CSV files")
        info_label.setStyleSheet("color: #ffffff; font-size: 11pt; font-weight: bold;")
        layout.addWidget(info_label)
        
        # Data selection group
        data_group = QGroupBox("Select Data to Export")
        data_layout = QVBoxLayout()
        
        # Create checkboxes for each data type
        self.export_checkboxes = {}
        
        export_types = [
            ("times", "Time Series", "Time points (seconds and datetime)"),
            ("pressures", "Pressure Data", "Pressure at all nodes over time (barg)"),
            ("mass_flows", "Mass Flow Data", "Mass flow rates between nodes over time (kg/h)"),
            ("line_pack", "Line Pack Data", "Total gas inventory over time (kg)"),
            ("temperatures", "Temperature Data", "Temperature boundary conditions (°C)"),
            ("conservation", "Mass Conservation", "Mass conservation analysis metrics"),
            ("config", "Configuration", "Complete simulation configuration parameters"),
            ("trip_events", "HRM Trip Events", "HRM trip detection events and timing"),
            ("summary", "Simulation Summary", "Key simulation results and performance metrics")
        ]
        
        for key, name, tooltip in export_types:
            checkbox = QCheckBox(name)
            checkbox.setToolTip(tooltip)
            checkbox.setStyleSheet("font-size: 10pt;")
            # Default selections - most commonly used data
            if key in ["times", "pressures", "mass_flows", "summary"]:
                checkbox.setChecked(True)
            self.export_checkboxes[key] = checkbox
            data_layout.addWidget(checkbox)
        
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)
        
        # Selection buttons
        select_layout = QHBoxLayout()
        select_layout.setSpacing(15)
        
        select_all_export_btn = QPushButton("✓ Select All")
        select_all_export_btn.clicked.connect(self.select_all_exports)
        select_all_export_btn.setToolTip("Select all data types for export")
        
        deselect_all_export_btn = QPushButton("✗ Deselect All")
        deselect_all_export_btn.clicked.connect(self.deselect_all_exports)
        deselect_all_export_btn.setToolTip("Deselect all data types")
        
        select_layout.addWidget(select_all_export_btn)
        select_layout.addWidget(deselect_all_export_btn)
        select_layout.addStretch()
        
        layout.addSpacing(10)
        layout.addLayout(select_layout)
        layout.addSpacing(10)
        
        # Export options group
        export_group = QGroupBox("Export Options")
        export_layout = QVBoxLayout()
        
        # File format selection
        format_layout = QHBoxLayout()
        format_label = QLabel("File Format:")
        format_label.setMinimumWidth(120)
        format_label.setStyleSheet("color: #ffffff;")
        
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(["CSV (Comma Separated)", "TSV (Tab Separated)", "Excel (.xlsx)"])
        self.export_format_combo.setCurrentIndex(0)
        self.export_format_combo.setFixedWidth(200)
        
        format_layout.addWidget(format_label)
        format_layout.addWidget(self.export_format_combo)
        format_layout.addStretch()
        export_layout.addLayout(format_layout)
        
        # Include headers option
        self.include_headers_check = QCheckBox("Include column headers")
        self.include_headers_check.setChecked(True)
        self.include_headers_check.setToolTip("Include descriptive headers in exported files")
        export_layout.addWidget(self.include_headers_check)
        
        # Include timestamps option
        self.include_timestamps_check = QCheckBox("Include datetime timestamps")
        self.include_timestamps_check.setChecked(True)
        self.include_timestamps_check.setToolTip("Convert time to datetime format using simulation start time")
        export_layout.addWidget(self.include_timestamps_check)
        
        # Unit conversion options
        self.convert_units_check = QCheckBox("Convert to engineering units")
        self.convert_units_check.setChecked(True)
        self.convert_units_check.setToolTip("Convert pressures to barg, mass flows to kg/h, temperatures to °C")
        export_layout.addWidget(self.convert_units_check)
        
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)
        
        # Export buttons
        button_layout = QVBoxLayout()
        button_layout.setSpacing(15)
        
        self.export_selected_btn = QPushButton("📁 Export Selected Data")
        self.export_selected_btn.clicked.connect(self.export_selected_data)
        self.export_selected_btn.setEnabled(False)
        self.export_selected_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7a2d;
                font-weight: bold;
                font-size: 12px;
                min-height: 35px;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
            }
        """)
        self.export_selected_btn.setToolTip("Export selected data types to CSV files")
        button_layout.addWidget(self.export_selected_btn)
        
        export_info = QLabel("⚠️ Note: Run simulation first to enable data export")
        export_info.setStyleSheet("color: #ffcc00; font-size: 9pt;")
        button_layout.addWidget(export_info)
        
        layout.addLayout(button_layout)
        layout.addStretch()
        
        return widget

    def select_all_exports(self):
        """Select all export checkboxes."""
        for checkbox in self.export_checkboxes.values():
            checkbox.setChecked(True)
    
    def deselect_all_exports(self):
        """Deselect all export checkboxes."""
        for checkbox in self.export_checkboxes.values():
            checkbox.setChecked(False)

    def export_selected_data(self):
        """Export selected simulation data to CSV files."""
        if self.results is None:
            QMessageBox.warning(self, "No Data", "Please run a simulation first to generate data for export.")
            return
        
        # Get selected data types
        selected_types = []
        for key, checkbox in self.export_checkboxes.items():
            if checkbox.isChecked():
                selected_types.append(key)
        
        if not selected_types:
            QMessageBox.warning(self, "No Selection", "Please select at least one data type to export.")
            return
        
        # Choose export directory (default to data/ folder)
        export_dir = QFileDialog.getExistingDirectory(
            self, "Select Export Directory", 
            self.get_repo_path("data"), 
            QFileDialog.Option.ShowDirsOnly
        )
        
        if not export_dir:
            return
        
        try:
            # Get export options
            format_index = self.export_format_combo.currentIndex()
            include_headers = self.include_headers_check.isChecked()
            include_timestamps = self.include_timestamps_check.isChecked()
            convert_units = self.convert_units_check.isChecked()
            
            # Determine file extension
            if format_index == 0:  # CSV
                file_ext = ".csv"
                separator = ","
            elif format_index == 1:  # TSV
                file_ext = ".tsv"
                separator = "\t"
            else:  # Excel
                file_ext = ".xlsx"
                separator = ","
            
            exported_files = []
            
            # Get simulation start datetime for timestamp conversion
            start_dt = None
            if include_timestamps and 'simulation_start_datetime' in self.results:
                start_dt = self.results['simulation_start_datetime']
            
            # Export each selected data type
            for data_type in selected_types:
                try:
                    filename = f"simulation_{data_type}{file_ext}"
                    filepath = os.path.join(export_dir, filename)
                    
                    if data_type == "times":
                        self._export_times_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "pressures":
                        self._export_pressures_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "mass_flows":
                        self._export_mass_flows_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "line_pack":
                        self._export_line_pack_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "temperatures":
                        self._export_temperatures_data(filepath, separator, include_headers, include_timestamps, start_dt, convert_units)
                    elif data_type == "densities":
                        self._export_densities_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "viscosities":
                        self._export_viscosities_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "conservation":
                        self._export_conservation_data(filepath, separator, include_headers)
                    elif data_type == "config":
                        self._export_config_data(filepath, separator, include_headers)
                    elif data_type == "trip_events":
                        self._export_trip_events_data(filepath, separator, include_headers, include_timestamps, start_dt)
                    elif data_type == "summary":
                        self._export_summary_data(filepath, separator, include_headers, convert_units)
                    
                    exported_files.append(filename)
                    
                except Exception as e:
                    error_msg = f"Error exporting {data_type}: {str(e)}"
                    self.output_text.append(f"❌ {error_msg}")
                    continue
            
            # Show success message
            if exported_files:
                success_msg = f"Successfully exported {len(exported_files)} files to:\n{export_dir}\n\nFiles:\n" + "\n".join(f"• {f}" for f in exported_files)
                QMessageBox.information(self, "Export Complete", success_msg)
                self.output_text.append(f"\n✓ Exported {len(exported_files)} data files to: {export_dir}")
            else:
                QMessageBox.warning(self, "Export Failed", "No files were successfully exported.")
                
        except Exception as e:
            error_msg = f"Export error: {str(e)}"
            self.output_text.append(f"\n❌ {error_msg}")
            QMessageBox.critical(self, "Export Error", error_msg)

    def _export_times_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export time series data."""
        times = self.results['times']
        
        # Create DataFrame
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_pressures_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export pressure data."""
        times = self.results['times']
        pressures = self.results['pressures']
        
        # Debug: Check array shapes
        print(f"Pressure array shape: {pressures.shape}")
        print(f"Times array shape: {times.shape}")
        
        # Handle different array orientations
        if pressures.shape[0] == len(times):
            # Shape is (n_times, n_nodes)
            n_nodes = pressures.shape[1]
            pressure_data = pressures
        else:
            # Shape is (n_nodes, n_times) - transpose it
            pressure_data = pressures.T
            n_nodes = pressures.shape[0]
        
        # Create DataFrame with proper structure
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Add pressure columns
        if convert_units:
            # Convert Pa to barg
            P_atm_pa = 101325.0
            for i in range(n_nodes):
                pressure_barg = (pressure_data[:, i] - P_atm_pa) / 1e5
                data[f'Pressure_Node_{i+1}_barg'] = pressure_barg
        else:
            # Keep in Pa
            for i in range(n_nodes):
                data[f'Pressure_Node_{i+1}_Pa'] = pressure_data[:, i]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_mass_flows_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export mass flow data."""
        times = self.results['times']
        mass_flows = self.results['mass_flows']
        
        # Debug: Check array shapes
        print(f"Mass flow array shape: {mass_flows.shape}")
        print(f"Times array shape: {times.shape}")
        
        # Handle different array orientations
        if mass_flows.shape[0] == len(times):
            # Shape is (n_times, n_segments)
            n_segments = mass_flows.shape[1]
            mass_flow_data = mass_flows
        else:
            # Shape is (n_segments, n_times) - transpose it
            mass_flow_data = mass_flows.T
            n_segments = mass_flows.shape[0]
        
        # Create DataFrame with proper structure
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Add mass flow columns
        if convert_units:
            # Convert kg/s to kg/h
            for i in range(n_segments):
                mass_flow_kg_h = mass_flow_data[:, i] * 3600
                data[f'MassFlow_Segment_{i+1}_kg_per_h'] = mass_flow_kg_h
        else:
            # Keep in kg/s
            for i in range(n_segments):
                data[f'MassFlow_Segment_{i+1}_kg_per_s'] = mass_flow_data[:, i]
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_line_pack_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export line pack data."""
        times = self.results['times']
        line_pack = self.results['line_pack']
        
        # Create DataFrame
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['LinePack_kg'] = line_pack
        data['LinePack_tonnes'] = line_pack / 1000.0
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_temperatures_data(self, filepath, separator, include_headers, include_timestamps, start_dt, convert_units=True):
        """Export temperature data (computed from results)."""
        # Note: Temperature data would need to be computed from the simulation
        # For now, create a placeholder implementation
        times = self.results['times']
        
        # Create basic temperature data (this would need to be enhanced)
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        # Get boundary temperatures from config
        config = self.results.get('config', {})
        operating = config.get('operating')
        if operating:
            if convert_units:
                # Convert K to °C
                T_inlet_C = operating.T_inlet - 273.15
                T_outlet_C = operating.T_outlet - 273.15
                data['Inlet_Temp_C'] = [T_inlet_C] * len(times)
                data['Outlet_Temp_C'] = [T_outlet_C] * len(times)
            else:
                # Keep in K
                data['Inlet_Temp_K'] = [operating.T_inlet] * len(times)
                data['Outlet_Temp_K'] = [operating.T_outlet] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_densities_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export density data (computed from results)."""
        # Placeholder implementation - would need to compute densities from pressure/temperature
        times = self.results['times']
        
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['Note'] = ['Density calculation not yet implemented'] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_viscosities_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export viscosity data (computed from results)."""
        # Placeholder implementation - would need to compute viscosities from pressure/temperature
        times = self.results['times']
        
        data = {'Time_seconds': times}
        
        if include_timestamps and start_dt:
            timestamps = [start_dt + timedelta(seconds=float(t)) for t in times]
            data['DateTime'] = [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in timestamps]
        
        data['Note'] = ['Viscosity calculation not yet implemented'] * len(times)
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_conservation_data(self, filepath, separator, include_headers):
        """Export mass conservation analysis data."""
        conservation = self.results.get('conservation', {})
        
        data = {
            'Metric': ['Mean Absolute Error', 'Max Absolute Error', 'RMS Error', 'Normalized Mean Abs Error'],
            'Value': [
                conservation.get('mean_abs_error', 0),
                conservation.get('max_abs_error', 0),
                conservation.get('rms_error', 0),
                conservation.get('norm_mean_abs_error', 0)
            ],
            'Unit': ['kg/s', 'kg/s', 'kg/s', '%']
        }
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_config_data(self, filepath, separator, include_headers):
        """Export simulation configuration data."""
        try:
            config_dict = self.get_config_dict_for_export()
            
            # Flatten configuration for CSV export
            data = []
            for key, value in config_dict.items():
                if isinstance(value, (int, float, str, bool)):
                    data.append({'Parameter': key, 'Value': str(value)})
                elif isinstance(value, (list, tuple, np.ndarray)):
                    data.append({'Parameter': key, 'Value': str(list(value))})
                else:
                    data.append({'Parameter': key, 'Value': str(value)})
            
            df = pd.DataFrame(data)
            
            if filepath.endswith('.xlsx'):
                df.to_excel(filepath, index=False, header=include_headers)
            else:
                df.to_csv(filepath, sep=separator, index=False, header=include_headers)
                
        except Exception as e:
            # Fallback: export basic config info
            config = self.results.get('config', {})
            data = {'Parameter': ['Configuration Export Error'], 'Value': [str(e)]}
            df = pd.DataFrame(data)
            
            if filepath.endswith('.xlsx'):
                df.to_excel(filepath, index=False, header=include_headers)
            else:
                df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_trip_events_data(self, filepath, separator, include_headers, include_timestamps, start_dt):
        """Export HRM trip events data."""
        # This will be populated when we implement trip detection
        times = self.results['times']
        
        data = {'Time_seconds': [], 'Event_Type': [], 'Description': []}
        
        if include_timestamps and start_dt:
            data['DateTime'] = []
        
        # Placeholder: Check if trip events exist in results
        trip_events = self.results.get('trip_events', [])
        
        if not trip_events:
            # No trip events detected
            data['Time_seconds'] = [0]
            data['Event_Type'] = ['No Trip Events']
            data['Description'] = ['No HRM trip events detected during simulation']
            if include_timestamps and start_dt:
                data['DateTime'] = [start_dt.strftime('%Y-%m-%d %H:%M:%S')]
        else:
            # Export actual trip events
            for event in trip_events:
                data['Time_seconds'].append(event.get('time', 0))
                data['Event_Type'].append(event.get('type', 'Trip'))
                data['Description'].append(event.get('description', 'HRM Trip Event'))
                if include_timestamps and start_dt:
                    event_dt = start_dt + timedelta(seconds=float(event.get('time', 0)))
                    data['DateTime'].append(event_dt.strftime('%Y-%m-%d %H:%M:%S'))
        
        df = pd.DataFrame(data)
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def _export_summary_data(self, filepath, separator, include_headers, convert_units=True):
        """Export simulation summary data."""
        import numpy as np
        
        # Collect key simulation metrics
        times = self.results['times']
        pressures = self.results['pressures']
        mass_flows = self.results['mass_flows']
        line_pack = self.results['line_pack']
        conservation = self.results.get('conservation', {})
        config = self.results.get('config', {})
        trip_events = self.results.get('trip_events', [])
        
        # Handle array orientation for pressures and mass flows
        if pressures.shape[0] == len(times):
            outlet_pressures = pressures[:, -1]  # Last node
            inlet_mass_flows = mass_flows[:, 0]   # First segment
        else:
            outlet_pressures = pressures[-1, :]  # Last node
            inlet_mass_flows = mass_flows[0, :]   # First segment
        
        # Calculate summary metrics
        simulation_duration_h = times[-1] / 3600
        
        if convert_units:
            # Convert to engineering units
            P_atm_pa = 101325.0
            outlet_p_min_barg = (np.min(outlet_pressures) - P_atm_pa) / 1e5
            outlet_p_max_barg = (np.max(outlet_pressures) - P_atm_pa) / 1e5
            outlet_p_avg_barg = (np.mean(outlet_pressures) - P_atm_pa) / 1e5
            mass_flow_min_kg_h = np.min(inlet_mass_flows) * 3600
            mass_flow_max_kg_h = np.max(inlet_mass_flows) * 3600
            mass_flow_avg_kg_h = np.mean(inlet_mass_flows) * 3600
            pressure_units = "barg"
            flow_units = "kg/h"
        else:
            # Keep SI units
            outlet_p_min_barg = np.min(outlet_pressures)
            outlet_p_max_barg = np.max(outlet_pressures)
            outlet_p_avg_barg = np.mean(outlet_pressures)
            mass_flow_min_kg_h = np.min(inlet_mass_flows)
            mass_flow_max_kg_h = np.max(inlet_mass_flows)
            mass_flow_avg_kg_h = np.mean(inlet_mass_flows)
            pressure_units = "Pa"
            flow_units = "kg/s"
        
        # Create summary data
        summary_data = []
        
        # Simulation info
        summary_data.extend([
            ["Simulation Duration", f"{simulation_duration_h:.2f}", "hours"],
            ["Time Steps", str(len(times)), "steps"],
            ["Spatial Nodes", str(pressures.shape[-1] if pressures.shape[0] == len(times) else pressures.shape[0]), "nodes"],
            
            # Outlet pressure statistics
            [f"Min Outlet Pressure", f"{outlet_p_min_barg:.3f}", pressure_units],
            [f"Max Outlet Pressure", f"{outlet_p_max_barg:.3f}", pressure_units],
            [f"Avg Outlet Pressure", f"{outlet_p_avg_barg:.3f}", pressure_units],
            
            # Mass flow statistics
            [f"Min Mass Flow", f"{mass_flow_min_kg_h:.2f}", flow_units],
            [f"Max Mass Flow", f"{mass_flow_max_kg_h:.2f}", flow_units],
            [f"Avg Mass Flow", f"{mass_flow_avg_kg_h:.2f}", flow_units],
            
            # Line pack statistics
            ["Min Line Pack", f"{np.min(line_pack):.1f}", "kg"],
            ["Max Line Pack", f"{np.max(line_pack):.1f}", "kg"],
            ["Avg Line Pack", f"{np.mean(line_pack):.1f}", "kg"],
            ["Line Pack Change", f"{line_pack[-1] - line_pack[0]:.1f}", "kg"],
        ])
        
        # Conservation metrics
        if conservation:
            summary_data.extend([
                ["Mass Conservation Error (Mean)", f"{conservation.get('mean_abs_error', 0):.2e}", "kg/s"],
                ["Mass Conservation Error (Max)", f"{conservation.get('max_abs_error', 0):.2e}", "kg/s"],
                ["Mass Conservation Error (RMS)", f"{conservation.get('rms_error', 0):.2e}", "kg/s"],
            ])
        
        # Trip events
        if trip_events:
            trip_time_h = trip_events[0]['time'] / 3600
            summary_data.append(["HRM Trip Time", f"{trip_time_h:.3f}", "hours"])
            trip_pressure = trip_events[0].get('pressure_barg', 'N/A')
            if isinstance(trip_pressure, (int, float)):
                summary_data.append(["HRM Trip Pressure", f"{trip_pressure:.2f}", "barg"])
        else:
            summary_data.append(["HRM Trip Events", "None Detected", "-"])
        
        # Configuration summary
        operating = config.get('operating')
        if operating:
            if convert_units:
                inlet_p_barg = (operating.p_inlet - 101325) / 1e5
                outlet_p_barg = (operating.p_outlet - 101325) / 1e5
                inlet_t_c = operating.T_inlet - 273.15
                outlet_t_c = operating.T_outlet - 273.15
                mass_flow_kg_h = operating.mass_flow * 3600
                summary_data.extend([
                    ["Config: Inlet Pressure", f"{inlet_p_barg:.2f}", "barg"],
                    ["Config: Outlet Pressure", f"{outlet_p_barg:.2f}", "barg"],
                    ["Config: Inlet Temperature", f"{inlet_t_c:.1f}", "°C"],
                    ["Config: Outlet Temperature", f"{outlet_t_c:.1f}", "°C"],
                    ["Config: Mass Flow", f"{mass_flow_kg_h:.1f}", "kg/h"],
                ])
        
        # Pipeline info
        pipeline = config.get('pipeline')
        if pipeline:
            summary_data.extend([
                ["Pipeline Length", f"{pipeline.length/1000:.2f}", "km"],
                ["Pipeline Diameter", f"{pipeline.diameter*1000:.1f}", "mm"],
                ["Pipeline Roughness", f"{pipeline.roughness*1000:.3f}", "mm"],
            ])
        
        # Create DataFrame
        df = pd.DataFrame(summary_data, columns=['Parameter', 'Value', 'Units'])
        
        if filepath.endswith('.xlsx'):
            df.to_excel(filepath, index=False, header=include_headers)
        else:
            df.to_csv(filepath, sep=separator, index=False, header=include_headers)

    def set_datetime_cell(self, table, row, col, datetime_value):
        """Set a QDateTimeEdit widget in a table cell."""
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
        """Get datetime from a table cell (either widget or item)."""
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
            global_input_row['label'].setEnabled(False)
        else:
            # Revert to 2 columns
            table.setColumnCount(2)
            table.setHorizontalHeaderLabels(["Date/Time", "Value"])
            
            # Enable global input
            global_input_row['spinbox'].setEnabled(True)
            global_input_row['label'].setEnabled(True)

    def import_boundary_csv(self, table):
        """Import boundary condition data from CSV file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Import Boundary Conditions CSV", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not file_path:
            return
            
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
            
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to import CSV:\n\n{str(e)}")
            self.output_text.append(f"❌ CSV Import failed: {str(e)}")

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

    def validate_boundary_table(self, table, table_name):
        """Validate boundary condition table data and convert datetime to hours."""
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
        
        # Output text area
        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setFont(QFont("Courier", 10))
        self.output_text.setPlaceholderText("Simulation output will appear here...")
        layout.addWidget(self.output_text)
        
        return widget
        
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
        return {'layout': layout, 'spinbox': spinbox}
        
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
        return {'layout': layout, 'spinbox': spinbox}
        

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

    def load_elevation_file(self):
        """Load elevation profile from CSV file."""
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
                self.elevation_file_label.setText(f"✓ {filename} ({len(x_data)} points)")
                self.elevation_file_label.setStyleSheet("color: #00ff00; font-weight: bold;")
                
                self.output_text.append(f"✓ Loaded elevation profile: {filename}")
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

    def load_pvt_file(self):
        """Load PVT lookup table from NPZ file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select PVT Lookup NPZ File",
            self.get_repo_path("lookup_tables"),
            "NPZ Files (*.npz);;All Files (*)"
        )
        
        if file_path:
            try:
                # Load and validate NPZ
                data = np.load(file_path, allow_pickle=True)
                
                # Check required arrays
                required_keys = ['P_grid', 'T_grid', 'rho_grid', 'drho_dp_grid', 'viscosity_grid']
                missing_keys = [k for k in required_keys if k not in data]
                
                if missing_keys:
                    raise ValueError(f"NPZ file missing required data: {', '.join(missing_keys)}")
                
                # Load metadata
                if 'metadata' in data:
                    import json
                    metadata = json.loads(str(data['metadata']))
                    fluid_name = metadata.get('fluid_name', 'Unknown')
                    mixture_name = metadata.get('mixture_name', None)
                    composition = metadata.get('composition', None)
                    p_min = metadata.get('p_min', 0) / 1e5
                    p_max = metadata.get('p_max', 0) / 1e5
                    T_min = metadata.get('T_min', 0)
                    T_max = metadata.get('T_max', 0)
                    nP = metadata.get('nP', 0)
                    nT = metadata.get('nT', 0)
                else:
                    fluid_name = "Unknown"
                    mixture_name = None
                    composition = None
                    p_min = p_max = T_min = T_max = nP = nT = 0
                
                # Store file path and fluid/mixture names
                self.pvt_file_path = file_path
                self.loaded_fluid_name = fluid_name
                self.loaded_mixture_name = mixture_name
                
                # Update label
                filename = Path(file_path).name
                self.pvt_file_label.setText(f"✓ {filename}")
                self.pvt_file_label.setStyleSheet("color: #00ff00; font-weight: bold;")
                
                # Display information
                self.output_text.append(f"✓ Loaded PVT lookup table: {filename}")
                if composition:
                    self.output_text.append(f"  Multi-Component Mixture")
                    # Show top 3 components
                    top_comps = sorted(composition.items(), key=lambda x: x[1], reverse=True)[:3]
                    for comp, frac in top_comps:
                        self.output_text.append(f"    {comp}: {frac:.4%}")
                else:
                    self.output_text.append(f"  Fluid: {fluid_name}")
                
                self.output_text.append(f"  Pressure range: {p_min:.1f} - {p_max:.1f} bar")
                self.output_text.append(f"  Temperature range: {T_min:.1f} - {T_max:.1f} K")
                self.output_text.append(f"  Grid size: {nP} × {nT} points\n")
                
                # Enable PVT plot viewer and detect plot directory
                parent_dir = Path(file_path).parent
                self.pvt_plot_dir = parent_dir
                
                # Check if HTML plots exist in the same directory
                html_files = list(parent_dir.glob("*.html"))
                if html_files:
                    self.pvt_view_btn.setEnabled(True)
                    self.output_text.append(f"  Found {len(html_files)} HTML plot(s) in directory")
                else:
                    self.output_text.append("  Note: No HTML plots found. Generate them with PVT_lookup.py")
                
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Error Loading PVT File",
                    f"Failed to load PVT lookup table:\n{str(e)}"
                )
                self.pvt_file_label.setText("✗ Load failed")
                self.pvt_file_label.setStyleSheet("color: #ff5555;")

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
            self.composition_label.setText(f"✓ {comp_str}")
            self.composition_label.setStyleSheet("color: #00ff00; font-weight: bold;")
            
            # Enable PVT generate button
            self.pvt_generate_btn.setEnabled(True)
            
            self.output_text.append(f"✓ Gas composition defined:")
            for comp, frac in sorted(composition.items(), key=lambda x: x[1], reverse=True):
                self.output_text.append(f"  {comp}: {frac:.4%}")
            self.output_text.append("")

    def add_elevation_row(self):
        """Add a new row to elevation table."""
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
        """Clear elevation table with confirmation."""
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
            self.rtol_input.setValue(1e-5)
            self.atol_input.setValue(1e-5)
            # Removed: use_lookup_check (now always uses NPZ)
            # Removed: lookup_points_input (fixed at 2000)
            self.use_cache_check.setChecked(True)
            
            # Boundary defaults
            self.bc_mode_combo.setCurrentIndex(0)
            
            # Reinitialize boundary tables with new datetime
            self.initialize_boundary_tables()
            
            self.output_text.append("\n✓ Reset to default values\n")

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
            
            if 'hrm_trip_pressure_barg' in config:
                self.hrm_trip_pressure_input['spinbox'].setValue(config['hrm_trip_pressure_barg'])
            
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
            if 'use_lru_cache' in config:
                self.use_cache_check.setChecked(config['use_lru_cache'])
            
            # Set boundary condition mode
            if 'bc_mode' in config:
                bc_mode_map = {'auto': 0, 'multiplier': 1, 'absolute': 2}
                self.bc_mode_combo.setCurrentIndex(bc_mode_map.get(config['bc_mode'], 0))
                
                if config['bc_mode'] == 'multiplier':
                    if 'inlet_times_hr' in config and 'inlet_multipliers' in config:
                        self.populate_boundary_table(self.inlet_table, config['inlet_times_hr'], config['inlet_multipliers'])
                    if 'outlet_times_hr' in config and 'outlet_multipliers' in config:
                        self.populate_boundary_table(self.outlet_table, config['outlet_times_hr'], config['outlet_multipliers'])
                    if 'inlet_transition' in config:
                        self.inlet_transition_input['spinbox'].setValue(config['inlet_transition'] / 3600.0)
                    if 'outlet_transition' in config:
                        self.outlet_transition_input['spinbox'].setValue(config['outlet_transition'] / 3600.0)
                        
                elif config['bc_mode'] == 'absolute':
                    if 'inlet_times_hr' in config and 'inlet_abs_values' in config:
                        self.populate_boundary_table(self.inlet_table, config['inlet_times_hr'], config['inlet_abs_values'])
                    if 'outlet_times_hr' in config and 'outlet_abs_values' in config:
                        self.populate_boundary_table(self.outlet_table, config['outlet_times_hr'], config['outlet_abs_values'])
                    if 'inlet_transition' in config:
                        self.inlet_transition_input['spinbox'].setValue(config['inlet_transition'] / 3600.0)
                    if 'outlet_transition' in config:
                        self.outlet_transition_input['spinbox'].setValue(config['outlet_transition'] / 3600.0)
            
            # Load external files if paths are provided
            if 'pvt_file' in config and config['pvt_file']:
                pvt_path = config['pvt_file']
                if not os.path.exists(pvt_path) and not os.isabs(pvt_path):
                    pvt_path = self.get_repo_path(pvt_path)
                if os.path.exists(pvt_path):
                    self.load_pvt_file_direct(pvt_path)
            
            if 'elevation_file' in config and config['elevation_file']:
                elev_path = config['elevation_file']
                if not os.path.exists(elev_path) and not os.isabs(elev_path):
                    elev_path = self.get_repo_path(elev_path)
                if os.path.exists(elev_path):
                    self.load_elevation_file_direct(elev_path)
            
            # Restore Elevation Table Data (Full state)
            if 'elevation_data' in config:
                self.set_table_data(self.elevation_table, config['elevation_data'])
            
            # Restore Gas Composition
            if 'gas_composition' in config:
                self.gas_composition = config['gas_composition']
                # Update label
                top_components = sorted(self.gas_composition.items(), key=lambda x: x[1], reverse=True)[:3]
                comp_str = ", ".join([f"{comp}: {frac:.1%}" for comp, frac in top_components])
                self.composition_label.setText(f"✓ {comp_str} (Imported)")
                self.composition_label.setStyleSheet("color: #88ccff; font-weight: bold;")
            
            # Restore Matching Tables
            if 'ss_matching_data' in config:
                self.set_table_data(self.ss_matching_table, config['ss_matching_data'])
            if 'tm_full_data' in config and config['tm_full_data'] is not None:
                # Reconstruct FULL internal transient_df for calibration routines
                try:
                    import pandas as pd
                    data = config['tm_full_data']
                    if data:
                        df = pd.DataFrame(data)
                        # Convert DATE column back to datetime
                        df['DATE'] = pd.to_datetime(df['DATE'])
                        self.transient_df = df
                        
                        self.tm_status_label.setText("Status: Data Loaded ✓")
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
            if 'ss_results' in config:
                res = config['ss_results']
                self.ss_matching_results = res
                self.ss_result_roughness.setText(f"Optimal Roughness: {res['optimal_roughness_mm']:.4f} mm")
                self.ss_result_error.setText(f"Mean Flow Error: {res['mae_mf']:.3f} kg/s")
                self.ss_result_roughness.show()
                self.ss_result_error.show()
                self.ss_status_label.setText("Calibration Loaded ✓")
                self.ss_status_label.setStyleSheet("color: #00ff00;")

            # Restore Transient Matching Models and Labels
            if 'tm_models' in config:
                self.tm_models = config['tm_models']
                self.tm_calibrated_model = self.tm_models.get('calibrated')
                self.tm_html_path = self.tm_models.get('html_path')
                
                if self.tm_calibrated_model:
                    m = self.tm_calibrated_model
                    kc_coeff = m['kc_mean'] if abs(m['kc_mean']) > 0.001 else 1.0
                    self.tm_res_cal.setText(
                        f"k_c = {kc_coeff:.4f} | R² = {m['r2']:.4f} | RMSE = {m['rmse']/1000:.1f}t"
                    )
                    self.tm_res_cal.setStyleSheet("color: #00ff00; font-weight: bold;")

                    self.tm_res_drift.setText(
                        f"b = {m['drift_kg_per_h']:.2f} kg/h | eps_inlet = {m['eps_inlet_kg_per_s']:.4f} kg/s"
                    )
                    self.tm_res_drift.setStyleSheet("color: #00ff00; font-weight: bold;")
                    
                    self.tm_view_plots_btn.setEnabled(True)
                    self.tm_export_btn.setEnabled(True)
                    self.tm_exec_status.setText("Calibration Loaded ✓")
                    self.tm_exec_status.setStyleSheet("color: #00ff00;")
            
            self.output_text.append(f"\n✓ Configuration imported from: {os.path.basename(file_path)}\n")
            QMessageBox.information(self, "Import Successful", f"Configuration loaded from:\n{file_path}")
            
        except Exception as e:
            error_msg = f"Error importing configuration: {str(e)}"
            self.output_text.append(f"\n❌ {error_msg}\n")
            QMessageBox.critical(self, "Import Error", error_msg)

    def export_configuration(self):
        """Export current simulation configuration to JSON file."""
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
            
            if 'simulation_start_datetime' in config:
                config['simulation_start_datetime'] = config['simulation_start_datetime'].isoformat()
            
            with open(file_path, 'w') as f:
                json.dump(config, f, indent=2, cls=NumpyEncoder)
            
            self.output_text.append(f"\n✓ Configuration exported to: {os.path.basename(file_path)}\n")
            QMessageBox.information(self, "Export Successful", f"Configuration saved to:\n{file_path}")
            
        except Exception as e:
            error_msg = f"Error exporting configuration: {str(e)}"
            self.output_text.append(f"\n❌ {error_msg}\n")
            QMessageBox.critical(self, "Export Error", error_msg)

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
                self.run_button.setText("▶ Start Simulation")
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
            self.output_text.append(f"  BC Mode: {config['bc_mode']}\n")
            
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
        
        # Re-enable buttons
        self.run_button.setEnabled(True)
        self.run_button.setText("▶ Run Simulation")
        
        # Enable Results tab plot viewers
        self.view_selected_btn.setEnabled(True)
        self.view_all_btn.setEnabled(True)
        
        # Enable Export tab
        self.export_selected_btn.setEnabled(True)
        
        self.output_text.append("\n✓ Results available - use Results tab to view individual plots")
        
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

            self.output_text.append("✓ All plots generated successfully")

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
            import PVT_lookup_multicomponent as PVT_multi
            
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
        self.pvt_file_label.setText(f"✓ {output_filename}")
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
            self.output_text.append(f"✓ Opened PVT plot: {plot_file.name}")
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
                    self.output_text.append("✓ Pressure Profiles")
                    
                elif plot_key == "pressure_time_series":
                    ISG.plot_pressure_time_series(self.results, pipeline_config)
                    self.output_text.append("✓ Pressure Time Series")
                
                elif plot_key == "pressure_time_series_interactive":
                    ISG.plot_pressure_time_series_interactive_simple(self.results, pipeline_config)
                    self.output_text.append("✓ Interactive Pressure Time Series (Button Mode)")
                
                elif plot_key == "pressure_heatmap":
                    ISG.plot_pressure_heatmap(self.results, pipeline_config)
                    self.output_text.append("✓ Pressure Heatmap (2D)")
                
                elif plot_key == "mass_flow_profiles":
                    ISG.plot_mass_flow_profiles(self.results, pipeline_config)
                    self.output_text.append("✓ Mass Flow Profiles")
                
                elif plot_key == "temperature_profile":
                    ISG.plot_temperature_profile(self.results, pipeline_config)
                    self.output_text.append("✓ Temperature Profile")
                
                elif plot_key == "density_profiles":
                    ISG.plot_density_profiles(self.results, pipeline_config)
                    self.output_text.append("✓ Density Profiles")
                
                elif plot_key == "viscosity_profiles":
                    ISG.plot_viscosity_profiles(self.results, pipeline_config)
                    self.output_text.append("✓ Viscosity Profiles")
                    
                elif plot_key == "boundary_flows":
                    ISG.plot_boundary_flows(self.results)
                    self.output_text.append("✓ Boundary Mass Flows")
                
                elif plot_key == "boundary_temps":
                    ISG.plot_boundary_temps(self.results)
                    self.output_text.append("✓ Boundary Temperatures")
                    
                elif plot_key == "mass_flow_heatmap":
                    ISG.plot_mass_flow_heatmap(self.results, pipeline_config)
                    self.output_text.append("✓ Mass Flow Heatmap")
                    
                elif plot_key == "line_pack":
                    ISG.plot_line_pack(self.results)
                    self.output_text.append("✓ Line Pack Evolution")
                
                elif plot_key == "elevation_profile":
                    ISG.plot_elevation_profile(self.results, pipeline_config)
                    self.output_text.append("✓ Pipeline Elevation Profile")
                    
                elif plot_key == "mass_conservation":
                    ISG.plot_mass_conservation(self.results)
                    self.output_text.append("✓ Mass Conservation Analysis")
            
            # Show all plots
            plt.show()
            self.output_text.append(f"\n✓ Generated {len(selected_plots)} plot(s)")
            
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
            
            self.output_text.append("✓ All plots generated successfully")
            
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

        config = {
            'diameter': self.diameter_input['spinbox'].value(),
            'roughness': self.roughness_input['spinbox'].value() / 1000,
            'n_nodes': self.nodes_input['spinbox'].value(),
            'pvt_file': self.pvt_file_path,
            'elevation_file': self.elevation_file_path,
            'elevation_data': self.get_table_data(self.elevation_table),
            'fluid_name': self.loaded_mixture_name or self.loaded_fluid_name or "Unknown",
            'mass_flow': self.mass_flow_input['spinbox'].value(),
            'p_inlet': p_in_pa,
            'p_outlet': p_out_pa,
            'T_inlet': T_in_K,
            'T_outlet': T_out_K,
            'hrm_trip_pressure_barg': float(self.hrm_trip_pressure_input['spinbox'].value()),
            't_end': t_end_seconds,
            'simulation_start_datetime': start_dt,
            'rtol': self.rtol_input.value(),
            'atol': self.atol_input.value(),
            'max_step': self.max_step_input['spinbox'].value(),
            'kc_multiplier': kc_multiplier,
            'kc_model': None,
            'drift_info': drift_info,
            'use_lru_cache': self.use_cache_check.isChecked(),
            'gas_composition': self.gas_composition,
            'ss_matching_data': self.get_table_data(self.ss_matching_table),
            'tm_full_data': self.transient_df.to_dict(orient='records') if self.transient_df is not None else None,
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
                config['inlet_times_hr'] = inlet_times_hr
                config['inlet_multipliers'] = inlet_values
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0
                
                outlet_times_hr, outlet_values = self.read_boundary_table(self.outlet_table)
                config['outlet_times_hr'] = outlet_times_hr
                config['outlet_multipliers'] = outlet_values
                config['outlet_transition'] = self.outlet_transition_input['spinbox'].value() * 3600.0
            except:
                pass
        else:
            config['bc_mode'] = 'absolute'
            try:
                inlet_times_hr, inlet_values = self.read_boundary_table(self.inlet_table)
                config['inlet_times_hr'] = inlet_times_hr
                config['inlet_abs_values'] = inlet_values
                config['inlet_transition'] = self.inlet_transition_input['spinbox'].value() * 3600.0
                
                outlet_times_hr, outlet_values = self.read_boundary_table(self.outlet_table)
                config['outlet_times_hr'] = outlet_times_hr
                config['outlet_abs_values'] = outlet_values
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
            self.pvt_file_label.setText(f"✓ {os.path.basename(file_path)} ({fluid_display})")
            self.pvt_file_label.setStyleSheet("color: #00ff00; font-style: normal;")
        except Exception as e:
            raise Exception(f"Failed to load PVT file: {str(e)}")

    def load_elevation_file_direct(self, file_path):
        """Load elevation file directly (used by import_configuration)."""
        try:
            df = pd.read_csv(file_path)
            if 'x' not in df.columns or 'z' not in df.columns:
                raise ValueError("CSV must contain 'x' and 'z' columns")
            
            self.elevation_file_path = file_path
            self.elevation_file_label.setText(f"✓ {os.path.basename(file_path)}")
            self.elevation_file_label.setStyleSheet("color: #00ff00; font-style: normal;")
            
            self.elevation_table.setRowCount(len(df))
            for i, row in df.iterrows():
                self.elevation_table.setItem(i, 0, QTableWidgetItem(str(row['x'])))
                self.elevation_table.setItem(i, 1, QTableWidgetItem(str(row['z'])))
        except Exception as e:
            raise Exception(f"Failed to load elevation file: {str(e)}")


def main():
    """Main entry point for the application."""
    app = QApplication(sys.argv)
    
    # Set application-wide font
    font = QFont("Segoe UI", 9)
    app.setFont(font)
    
    # Create and show main window
    window = PipelineSimulatorGUI()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
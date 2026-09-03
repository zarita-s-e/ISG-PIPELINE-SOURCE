import sys
import io
import contextlib
import numpy as np
from pathlib import Path
from PyQt6.QtCore import QThread, pyqtSignal
from scipy.optimize import minimize_scalar
import engine as ISG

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
            import engine.PVT_lookup as PVT_lookup
            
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
            self.progress.emit(f"✅ NPZ file created: {Path(output_file).name}")
            
            # Step 5: Generate plots
            self.progress.emit("Generating 3D surface plots...")
            generator.plot_property_surfaces_plotly(save_plots=True)
            
            self.progress.emit("Generating contour plots...")
            generator.plot_property_contours_plotly(save_plots=True)
            
            self.progress.emit("✅ HTML plots generated successfully")
            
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
            import engine.PVT_lookup_multicomponent as PVT_multi
            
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
            self.progress.emit(f"✅ NPZ file created: {Path(output_file).name}")
            
            # Step 5: Generate plots
            self.progress.emit("Generating 3D surface plots...")
            generator.plot_property_surfaces_plotly(save_plots=True)
            
            self.progress.emit("Generating contour plots...")
            generator.plot_property_contours_plotly(save_plots=True)
            
            self.progress.emit("✅ HTML plots generated successfully")
            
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
            import engine.geo_kc_calibration as geo_kc_calibration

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





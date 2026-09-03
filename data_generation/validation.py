import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List
from .runner import SimulationResult
from .scenario import Scenario
from .config import GenerationConfig

@dataclass
class ValidationResult:
    status: str # "ACCEPTED" or "REJECTED"
    reason: str
    checks: Dict[str, bool] = field(default_factory=dict)

def validate_result(result: SimulationResult, scenario: Scenario, config: GenerationConfig) -> ValidationResult:
    """Run physical and numerical acceptance tests on the simulation result."""
    
    if result.status != "SUCCESS":
        return ValidationResult("REJECTED", f"Simulator failure: {result.reason}")
        
    checks = {}
    reasons = []
    
    # 1. Finite values
    has_nans = (
        np.isnan(result.kba_pressure).any() or 
        np.isnan(result.hrm_pressure).any() or
        np.isnan(result.kba_flow).any() or 
        np.isnan(result.hrm_flow).any()
    )
    checks["finite_values"] = not has_nans
    if has_nans:
        reasons.append("Contains NaN values")
        
    # 2. Pressure validity (e.g., > 10 barg, < 100 barg)
    min_p = min(result.kba_pressure.min(), result.hrm_pressure.min())
    max_p = max(result.kba_pressure.max(), result.hrm_pressure.max())
    p_valid = (min_p > 1e6) and (max_p < 1e7) # ~10 to 100 bar
    checks["pressure_validity"] = p_valid
    if not p_valid:
        reasons.append(f"Pressure out of bounds: [{min_p/1e5:.1f}, {max_p/1e5:.1f}] bar")
        
    # 3. Flow validity (no numerical explosions, < 10x nominal)
    max_abs_flow = max(np.abs(result.kba_flow).max(), np.abs(result.hrm_flow).max())
    f_valid = max_abs_flow < 500.0 # ~500 kg/s is massive
    checks["flow_validity"] = f_valid
    if not f_valid:
        reasons.append(f"Flow explosion: max {max_abs_flow:.1f} kg/s")
        
    # 4. Mass conservation
    mass_conserved = result.mass_conservation_error < 5.0 # < 5% error
    checks["mass_conservation"] = mass_conserved
    if not mass_conserved:
        reasons.append(f"Mass conservation error too high: {result.mass_conservation_error:.1f}%")
        
    # 5. Temperature validity
    min_t = min(result.kba_temperature.min(), result.hrm_temperature.min())
    max_t = max(result.kba_temperature.max(), result.hrm_temperature.max())
    t_valid = (min_t > 200.0) and (max_t < 400.0)
    checks["temperature_validity"] = t_valid
    if not t_valid:
        reasons.append(f"Temperature out of bounds: [{min_t:.1f}, {max_t:.1f}] K")
        
    # 6. Boundary consistency (check if initial state matches requested IC)
    expected_kba_flow = scenario.initial_conditions['mass_flow']
    actual_kba_flow = result.kba_flow[0]
    bc_valid = abs(expected_kba_flow - actual_kba_flow) < max(1.0, 0.05 * expected_kba_flow)
    checks["boundary_consistency"] = bc_valid
    if not bc_valid:
        reasons.append(f"Boundary consistency failed: requested {expected_kba_flow:.1f}, got {actual_kba_flow:.1f}")
        
    # 7. State continuity (check for unphysical instantaneous jumps)
    if len(result.times) > 1:
        dp_dt = np.diff(result.kba_pressure) / np.diff(result.times)
        max_dp = np.abs(dp_dt).max()
        cont_valid = max_dp < 1e6 # 10 bar/s max
        checks["state_continuity"] = cont_valid
        if not cont_valid:
            reasons.append(f"State continuity failed: max dP/dt = {max_dp/1e5:.1f} bar/s")
    else:
        checks["state_continuity"] = True
        
    # 8. Steady-state hold validation
    # Extract the steady-hold window: [0, steady_hold_duration]
    steady_hold_dur = scenario.steady_hold_duration
    if steady_hold_dur > 0:
        steady_mask = (result.times >= 0) & (result.times <= steady_hold_dur)
        if not np.any(steady_mask):
            checks["steady_hold"] = False
            reasons.append("No data points in steady hold window")
        else:
            # We want to check stability for P, Q, T.
            # Using standard deviation or max-min as drift/stability metric.
            # Let's use max - min vs nominal tolerance.
            steady_check = True
            
            def check_steady(arr, name, tolerance_pct, nominal):
                # tolerance_pct is like 0.01 for 1%
                val_range = arr.max() - arr.min()
                allowed = tolerance_pct * abs(nominal)
                if allowed == 0:
                    allowed = 1e-6 # fallback for zero nominal
                if val_range > allowed:
                    reasons.append(f"Steady hold failed for {name}: drift {val_range:.3f} > allowed {allowed:.3f}")
                    return False
                return True
                
            steady_check &= check_steady(result.kba_flow[steady_mask], 'KBA_Q', config.steady_hold.tolerances['KBA_Q'], scenario.initial_conditions['mass_flow'])
            steady_check &= check_steady(result.hrm_flow[steady_mask], 'HRM_Q', config.steady_hold.tolerances['HRM_Q'], scenario.initial_conditions['mass_flow'])
            steady_check &= check_steady(result.kba_temperature[steady_mask], 'KBA_T', config.steady_hold.tolerances['KBA_T'], scenario.initial_conditions['T_inlet'])
            steady_check &= check_steady(result.hrm_temperature[steady_mask], 'HRM_T', config.steady_hold.tolerances['HRM_T'], scenario.initial_conditions['T_outlet'])
            steady_check &= check_steady(result.kba_pressure[steady_mask], 'KBA_P', config.steady_hold.tolerances['KBA_P'], scenario.initial_conditions['p_inlet'])
            steady_check &= check_steady(result.hrm_pressure[steady_mask], 'HRM_P', config.steady_hold.tolerances['HRM_P'], scenario.initial_conditions['p_outlet'])
            
            checks["steady_hold"] = steady_check
        
    status = "ACCEPTED" if all(checks.values()) else "REJECTED"
    reason = " | ".join(reasons) if reasons else "Passed all checks"
    
    return ValidationResult(status, reason, checks)

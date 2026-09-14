# ==============================================================================
# SCENARIO VALIDATION ENGINE
# ------------------------------------------------------------------------------
# This module performs rigorous post-simulation Quality Assurance (QA). Because
# boundary conditions are generated probabilistically, they can occasionally
# interact with the fluid dynamics to create physically impossible or numerically
# unstable scenarios (e.g., infinite pressure spikes, mass destruction).
#
# The `validate_result` function acts as a strict firewall: any scenario that
# violates these configured physical thresholds is rejected and discarded.
# ==============================================================================

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List
from .runner import SimulationResult
from .scenario import Scenario
from ..config import SimulationConfig


@dataclass
class ValidationResult:
    """Encapsulates the verdict of the validation checks."""

    status: str  # "ACCEPTED" if all checks pass, "REJECTED" otherwise
    reason: str  # Human-readable explanation of why a rejection occurred
    checks: Dict[str, bool] = field(
        default_factory=dict
    )  # Detailed breakdown of pass/fail per criteria


def validate_result(
    result: SimulationResult, scenario: Scenario, config: SimulationConfig
) -> ValidationResult:
    """
    Run comprehensive physical and numerical acceptance tests on the raw simulation output.
    """

    # 0. Immediate rejection if the SciPy ODE solver failed to converge
    if result.status != "SUCCESS":
        return ValidationResult("REJECTED", f"Simulator failure: {result.reason}")

    val = config.validation
    checks = {}
    reasons = []

    # ---------------------------------------------------------
    # 1. Finite Values Check (Numerical Stability)
    # ---------------------------------------------------------
    if val.finite_values_enabled:
        # Check for NaN (Not a Number) AND Inf in the critical timeseries arrays
        has_non_finite = (
            ~np.isfinite(result.inlet_pressure).all()
            or ~np.isfinite(result.outlet_pressure).all()
            or ~np.isfinite(result.inlet_flow).all()
            or ~np.isfinite(result.outlet_flow).all()
        )
        checks["finite_values"] = not has_non_finite
        if has_non_finite:
            reasons.append("Contains NaN or Inf values")

    # ---------------------------------------------------------
    # 2. Pressure Validity (Physical Limits)
    # ---------------------------------------------------------
    # The pressure must never drop below the minimum allowed (e.g., causing two-phase flow or collapse)
    # and must never exceed the maximum allowable operating pressure (MAOP).
    min_p = min(result.inlet_pressure.min(), result.outlet_pressure.min())
    max_p = max(result.inlet_pressure.max(), result.outlet_pressure.max())
    p_valid = (min_p >= val.pressure_min_Pa) and (max_p <= val.pressure_max_Pa)
    checks["pressure_validity"] = p_valid
    if not p_valid:
        reasons.append(
            f"Pressure out of bounds: [{min_p/1e5:.1f}, {max_p/1e5:.1f}] bar"
        )

    # ---------------------------------------------------------
    # 3. Flow Validity (Velocity Limits)
    # ---------------------------------------------------------
    # Prevents physically impossible gas velocities (approaching Mach 1).
    max_abs_flow = max(
        np.abs(result.inlet_flow).max(), np.abs(result.outlet_flow).max()
    )
    f_valid = max_abs_flow <= val.flow_max_absolute_kg_s
    checks["flow_validity"] = f_valid
    if not f_valid:
        reasons.append(f"Flow explosion: max {max_abs_flow:.1f} kg/s")

    # ---------------------------------------------------------
    # 4. Mass Conservation (Thermodynamic Integrity)
    # ---------------------------------------------------------
    # Compares the change in spatial linepack against the temporal integration
    # of the boundary flows. Discrepancies indicate solver inaccuracy.
    mass_conserved = result.mass_conservation_error <= val.mass_conservation_max_error
    checks["mass_conservation"] = mass_conserved
    if not mass_conserved:
        reasons.append(
            f"Mass conservation error too high: {result.mass_conservation_error:.1f}%"
        )

    # ---------------------------------------------------------
    # 5. Temperature Validity (Physical Limits)
    # ---------------------------------------------------------
    min_t = min(result.inlet_temperature.min(), result.outlet_temperature.min())
    max_t = max(result.inlet_temperature.max(), result.outlet_temperature.max())
    t_valid = (min_t >= val.temperature_min_K) and (max_t <= val.temperature_max_K)
    checks["temperature_validity"] = t_valid
    if not t_valid:
        reasons.append(f"Temperature out of bounds: [{min_t:.1f}, {max_t:.1f}] K")

    # ---------------------------------------------------------
    # 6. Boundary Consistency (Implementation Integrity)
    # ---------------------------------------------------------
    # Ensures the actual simulated flow at t=0 matches the theoretical initial condition
    expected_inlet_flow = scenario.initial_conditions["mass_flow"]
    actual_inlet_flow = result.inlet_flow[0]
    tolerance = max(
        val.boundary_consistency_min_tolerance,
        val.boundary_consistency_percent_tolerance * expected_inlet_flow,
    )
    bc_valid = abs(expected_inlet_flow - actual_inlet_flow) <= tolerance
    checks["boundary_consistency"] = bc_valid
    if not bc_valid:
        reasons.append(
            f"Boundary consistency failed: requested {expected_inlet_flow:.1f}, got {actual_inlet_flow:.1f}"
        )

    # ---------------------------------------------------------
    # 7. State Continuity - Pressure (Shockwave Filtering)
    # ---------------------------------------------------------
    # Rejects scenarios where pressure changes too rapidly (numerical shockwaves)
    if len(result.times) > 1:
        dp_dt_inlet = np.diff(result.inlet_pressure) / np.diff(result.times)
        dp_dt_outlet = np.diff(result.outlet_pressure) / np.diff(result.times)
        max_dp = max(np.abs(dp_dt_inlet).max(), np.abs(dp_dt_outlet).max())
        cont_valid = max_dp <= val.state_continuity_max_dP_dt_Pa_s
        checks["state_continuity_pressure"] = cont_valid
        if not cont_valid:
            reasons.append(
                f"State continuity failed: max dP/dt = {max_dp/1e5:.1f} bar/s"
            )
    else:
        checks["state_continuity_pressure"] = True

    # ---------------------------------------------------------
    # 8. Linepack Bounds
    # ---------------------------------------------------------
    # Ensure total gas inventory remains physically realistic
    if val.linepack_enabled:
        min_lp_t = result.linepack.min() / 1000.0
        max_lp_t = result.linepack.max() / 1000.0
        lp_valid = (min_lp_t >= val.linepack_min_tonnes) and (
            max_lp_t <= val.linepack_max_tonnes
        )
        checks["linepack_bounds"] = lp_valid
        if not lp_valid:
            reasons.append(
                f"Linepack out of bounds: [{min_lp_t:.1f}, {max_lp_t:.1f}] tonnes"
            )

    # ---------------------------------------------------------
    # 9. Flow Continuity (Acceleration Limits)
    # ---------------------------------------------------------
    if val.flow_continuity_enabled and len(result.times) > 1:
        dq_dt_inlet = np.diff(result.inlet_flow) / np.diff(result.times)
        dq_dt_outlet = np.diff(result.outlet_flow) / np.diff(result.times)
        max_dq = max(np.abs(dq_dt_inlet).max(), np.abs(dq_dt_outlet).max())
        fq_valid = max_dq <= val.flow_continuity_max_dq_dt
        checks["flow_continuity"] = fq_valid
        if not fq_valid:
            reasons.append(f"Flow continuity failed: max dq/dt = {max_dq:.1f} kg/s2")

    # ---------------------------------------------------------
    # 10. Temperature Continuity
    # ---------------------------------------------------------
    if val.temperature_continuity_enabled and len(result.times) > 1:
        dT_dt_inlet = np.diff(result.inlet_temperature) / np.diff(result.times)
        dT_dt_outlet = np.diff(result.outlet_temperature) / np.diff(result.times)
        max_dT = max(np.abs(dT_dt_inlet).max(), np.abs(dT_dt_outlet).max())
        t_cont_valid = max_dT <= val.temperature_continuity_max_dT_dt
        checks["temperature_continuity"] = t_cont_valid
        if not t_cont_valid:
            reasons.append(
                f"Temperature continuity failed: max dT/dt = {max_dT:.1f} K/s"
            )

    # ---------------------------------------------------------
    # 11. Flow Reversal (Backflow Limits)
    # ---------------------------------------------------------
    # Gas flowing backwards (negative mass flow) is allowed by Navier-Stokes,
    # but massive backflow might indicate unphysical vacuum creation.
    min_flow = min(result.inlet_flow.min(), result.outlet_flow.min())
    if not val.flow_reversal_allowed:
        rev_valid = min_flow >= 0
        checks["flow_reversal"] = rev_valid
        if not rev_valid:
            reasons.append(f"Flow reversal detected: min flow {min_flow:.1f} kg/s")
    else:
        rev_valid = min_flow >= -abs(val.flow_reversal_max_reverse_kg_s)
        checks["flow_reversal"] = rev_valid
        if not rev_valid:
            reasons.append(f"Excessive flow reversal: min flow {min_flow:.1f} kg/s")

    # ---------------------------------------------------------
    # 12. Max Pressure Drop (Friction/Distance bounds)
    # ---------------------------------------------------------
    if val.max_pressure_drop_enabled:
        drop = np.abs(result.inlet_pressure - result.outlet_pressure)
        max_drop = drop.max()
        drop_valid = max_drop <= val.max_pressure_drop_Pa
        checks["max_pressure_drop"] = drop_valid
        if not drop_valid:
            reasons.append(f"Max pressure drop exceeded: {max_drop/1e5:.1f} bar")

    # ---------------------------------------------------------
    # 13. Minimum Delivery Pressure (Contractual limits)
    # ---------------------------------------------------------
    if val.min_delivery_pressure_enabled:
        min_deliv = result.outlet_pressure.min()
        deliv_valid = min_deliv >= val.min_delivery_pressure_Pa
        checks["min_delivery_pressure"] = deliv_valid
        if not deliv_valid:
            reasons.append(f"Min delivery pressure violated: {min_deliv/1e5:.1f} bar")

    # ---------------------------------------------------------
    # 14. Numeric Instability (Ringing and TV) - First 30 Min Only
    # ---------------------------------------------------------
    if val.numeric_instability_enabled and len(result.times) > 2:
        # Enforce stability criteria strictly for the first 30 minutes (1800 seconds)
        t0 = result.times[0]
        mask_30min = (result.times - t0) <= 1800.0

        if np.sum(mask_30min) > 2:
            def check_flips(series, name, max_flips_30_min):
                diffs = np.diff(series)
                non_zero = diffs[diffs != 0]
                if len(non_zero) < 2:
                    return True
                flips = np.sum(non_zero[:-1] * non_zero[1:] < 0)
                if flips > max_flips_30_min:
                    reasons.append(
                        f"Numeric instability (Ringing in first 30 min) in {name}: {flips} flips > allowed {max_flips_30_min}"
                    )
                    return False
                return True

            def check_tv(series, name, max_ratio):
                tv = np.sum(np.abs(np.diff(series)))
                val_range = series.max() - series.min()
                if val_range < 1e-3:
                    return True  # flat
                ratio = tv / val_range
                if ratio > max_ratio:
                    reasons.append(
                        f"Numeric instability (TV in first 30 min) in {name}: TV/Range = {ratio:.1f} > {max_ratio}"
                    )
                    return False
                return True

            instability_valid = True
            for col, full_series in [
                ("INLET_P", result.inlet_pressure),
                ("OUTLET_P", result.outlet_pressure),
                ("INLET_Q", result.inlet_flow),
                ("OUTLET_Q", result.outlet_flow),
                ("LINEPACK", result.linepack),
            ]:
                series = full_series[mask_30min]
                thresholds = val.numeric_instability_thresholds.get(col)
                if thresholds:
                    max_flips_per_30 = thresholds.max_flips_per_30_min
                    max_tv = thresholds.max_tv_ratio
                else:
                    max_flips_per_30 = 100.0
                    max_tv = 5.0

                instability_valid &= check_flips(series, col, max_flips_per_30)
                instability_valid &= check_tv(series, col, max_tv)

            checks["numeric_instability"] = instability_valid
        else:
            checks["numeric_instability"] = True
    else:
        checks["numeric_instability"] = True

    # ---------------------------------------------------------
    # 15. Full Duration Integrity
    # ---------------------------------------------------------
    # Rejects scenarios where the solver crashed/aborted prior to reaching t_end
    if val.full_duration_required:
        end_diff = abs(result.times[-1] - scenario.simulation_end)
        dur_valid = end_diff < 1.0  # Within 1 second of requested end time
        checks["full_duration"] = dur_valid
        if not dur_valid:
            reasons.append(
                f"Did not reach full duration: ended at {result.times[-1]:.1f}s, expected {scenario.simulation_end:.1f}s"
            )

    # ---------------------------------------------------------
    # 16. Steady-State Hold Validation
    # ---------------------------------------------------------
    # Confirms that the initial mandatory hold period was truly flat, proving
    # that the spatial marching initialisation successfully found an equilibrium.
    steady_hold_dur = scenario.steady_hold_duration
    if steady_hold_dur > 0:
        steady_mask = (result.times >= 0) & (result.times <= steady_hold_dur)
        if not np.any(steady_mask):
            checks["steady_hold"] = False
            reasons.append("No data points in steady hold window")
        else:
            steady_check = True

            def check_steady(arr, name, tolerance_pct, nominal, abs_tol=None):
                val_range = arr.max() - arr.min()
                if abs_tol is not None:
                    if val_range > abs_tol:
                        reasons.append(
                            f"Steady hold failed for {name}: absolute drift {val_range:.3f} > allowed {abs_tol:.3f}"
                        )
                        return False

                allowed = tolerance_pct * abs(nominal)
                if allowed == 0:
                    allowed = 1e-6
                if val_range > allowed:
                    reasons.append(
                        f"Steady hold failed for {name}: drift {val_range:.3f} > allowed {allowed:.3f}"
                    )
                    return False
                return True

            steady_check &= check_steady(
                result.inlet_flow[steady_mask],
                "INLET_Q",
                config.steady_hold.tolerances["INLET_Q"],
                scenario.initial_conditions["mass_flow"],
                abs_tol=0.1,
            )
            steady_check &= check_steady(
                result.outlet_flow[steady_mask],
                "OUTLET_Q",
                config.steady_hold.tolerances["OUTLET_Q"],
                scenario.initial_conditions["mass_flow"],
                abs_tol=0.1,
            )
            steady_check &= check_steady(
                result.inlet_temperature[steady_mask],
                "INLET_T",
                config.steady_hold.tolerances["INLET_T"],
                scenario.initial_conditions["T_inlet"],
            )
            steady_check &= check_steady(
                result.outlet_temperature[steady_mask],
                "OUTLET_T",
                config.steady_hold.tolerances["OUTLET_T"],
                scenario.initial_conditions["T_outlet"],
            )
            steady_check &= check_steady(
                result.inlet_pressure[steady_mask],
                "INLET_P",
                config.steady_hold.tolerances["INLET_P"],
                scenario.initial_conditions["p_inlet"],
            )
            steady_check &= check_steady(
                result.outlet_pressure[steady_mask],
                "OUTLET_P",
                config.steady_hold.tolerances["OUTLET_P"],
                scenario.initial_conditions["p_outlet"],
            )
            checks["steady_hold"] = steady_check

    # Final verdict compilation
    status = "ACCEPTED" if all(checks.values()) else "REJECTED"
    reason = " | ".join(reasons) if reasons else "Passed all checks"

    return ValidationResult(status, reason, checks)

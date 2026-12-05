"""Exact Piecewise 16-Point Gauss-Legendre Quadrature & Telescoping Tests T-04 (SPEC-DG-V4.1 §3.1 & §9.1)."""

from __future__ import annotations

import numpy as np
import pytest

from data_generation.quadrature import (
    CANONICAL_DT_BASE_S,
    CANONICAL_N_KNOTS,
    CANONICAL_TOTAL_DURATION_S,
    canonical_base_grid,
    coarsen_instantaneous,
    coarsen_quadrature_telescoping,
    compute_backward_interval_quadrature,
    compute_boundary_quadratures,
    integrate_piecewise_gl16,
)
from engine.data_structures import BoundaryConditions


def test_piecewise_gl16_telescoping():
    """Verify T-04 (SPEC-DG-V4.1 §3.1 & §9.1):

    On a piecewise cubic + discontinuous step `BoundaryConditions` with a non-grid
    sub-interval breakpoint `t_bp`:
    - `u_bar_0 == u_BC(0)`.
    - Every 900 s backward interval GL-16 average matches the exact analytic integral
      to `< 1e-13`.
    - The 4-step unweighted telescoping mean matches the exact 3600 s analytic integral
      to `< 1e-14`.
    """
    # Place discontinuous step strictly inside a 900 s interval: t_bp = 48 h + 317.3 s = 173117.3 s
    t_bp = 48.0 * 3600.0 + 317.3
    # Second non-grid breakpoint inside another interval
    t_bp2 = 50.0 * 3600.0 + 612.7

    # Piecewise cubic + step discontinuity on [0, 864000] s:
    # For t < t_bp:   f(t) = a0 + a1*s + a2*s^2 + a3*s^3,   s = t / 3600
    # For t_bp <= t < t_bp2: f(t) = b0 + b1*s + b2*s^2 + b3*s^3  (with +18.5 jump!)
    # For t >= t_bp2: f(t) = c0 + c1*s + c2*s^2 + c3*s^3          (with -11.2 jump!)
    c_left = (110.0, 0.04, -1.5e-4, 2.0e-7)
    c_mid = (128.5, -0.06, 2.2e-4, -3.5e-7)
    c_right = (117.3, 0.02, -0.8e-4, 1.1e-7)

    def _poly_eval(t_s: np.ndarray | float, coeffs: tuple[float, float, float, float]):
        s = np.asarray(t_s, dtype=np.float64) / 3600.0
        a0, a1, a2, a3 = coeffs
        return a0 + s * (a1 + s * (a2 + s * a3))

    def _poly_exact_integral(a_s: float, b_s: float, coeffs: tuple[float, float, float, float]) -> float:
        """Cancellation-free exact integral of cubic polynomial on [a_s, b_s] via midpoint Taylor."""
        sa = float(a_s) / 3600.0
        sb = float(b_s) / 3600.0
        ds = sb - sa
        sm = 0.5 * (sa + sb)
        a0, a1, a2, a3 = coeffs
        p_mid = a0 + sm * (a1 + sm * (a2 + sm * a3))
        p_dd_half = a2 + 3.0 * a3 * sm  # p''(sm) / 2
        return 3600.0 * ds * (p_mid + (ds * ds / 12.0) * p_dd_half)

    def _analytic_integral(t0: float, t1: float) -> float:
        """Exact closed-form integral of the piecewise cubic + step function on [t0, t1]."""
        knots = [t0]
        if t0 < t_bp < t1:
            knots.append(t_bp)
        if t0 < t_bp2 < t1:
            knots.append(t_bp2)
        knots.append(t1)
        total = 0.0
        for a, b in zip(knots[:-1], knots[1:]):
            mid = 0.5 * (a + b)
            if mid < t_bp:
                c = c_left
            elif mid < t_bp2:
                c = c_mid
            else:
                c = c_right
            total += _poly_exact_integral(a, b, c)
        return total

    def piecewise_cubic_step(t):
        if np.ndim(t) == 0:
            tf = float(t)
            if tf < t_bp:
                return float(_poly_eval(tf, c_left))
            if tf < t_bp2:
                return float(_poly_eval(tf, c_mid))
            return float(_poly_eval(tf, c_right))
        t_arr = np.asarray(t, dtype=np.float64)
        out = np.empty_like(t_arr)
        m1 = t_arr < t_bp
        m2 = (t_arr >= t_bp) & (t_arr < t_bp2)
        m3 = t_arr >= t_bp2
        out[m1] = _poly_eval(t_arr[m1], c_left)
        out[m2] = _poly_eval(t_arr[m2], c_mid)
        out[m3] = _poly_eval(t_arr[m3], c_right)
        return out

    # Build canonical 900 s grid (961 knots, 0 .. 864000 s)
    step_idx, t_s = canonical_base_grid()
    assert step_idx.dtype == np.int16
    assert t_s.dtype == np.int32
    assert step_idx.size == CANONICAL_N_KNOTS == 961
    assert int(t_s[0]) == 0 and int(t_s[-1]) == CANONICAL_TOTAL_DURATION_S == 864_000
    assert np.all(np.diff(t_s) == CANONICAL_DT_BASE_S)

    t_float = t_s.astype(np.float64)
    bps = (t_bp, t_bp2)

    # Full BoundaryConditions object quadrature
    bc = BoundaryConditions(
        inlet_flow_func=piecewise_cubic_step,
        outlet_flow_func=lambda t: 105.0 + 0.0 * np.asarray(t, dtype=np.float64),
        Tinlet_func=lambda t: 319.15 + 2.0 * np.sin(2.0 * np.pi * np.asarray(t, dtype=np.float64) / 86400.0),
        Toutlet_func=lambda t: 291.01 + 1.0 * np.cos(2.0 * np.pi * np.asarray(t, dtype=np.float64) / 86400.0),
    )
    quads = compute_boundary_quadratures(bc, times_s=t_float, breakpoints_s=bps, order=16)
    u_bar_900 = quads["m_in_quad_kg_s"]
    assert u_bar_900.shape == (961,)

    # Exact k = 0 anchor: u_bar_0 == u_BC(0)
    assert u_bar_900[0] == pytest.approx(piecewise_cubic_step(0.0), rel=0.0, abs=1.0e-15)

    # Compare every single 900 s backward interval against closed-form analytic average
    analytic_900 = np.empty(961, dtype=np.float64)
    analytic_900[0] = piecewise_cubic_step(0.0)
    for k in range(1, 961):
        analytic_900[k] = _analytic_integral(t_float[k - 1], t_float[k]) / 900.0

    rel_err_900 = np.abs(u_bar_900 - analytic_900) / np.maximum(np.abs(analytic_900), 1.0)
    max_err_900 = float(np.max(rel_err_900))
    assert max_err_900 < 1.0e-13, (
        f"900 s GL-16 max relative error {max_err_900:.3e} >= 1e-13"
    )
    # Also check absolute error specifically on the sub-interval-split bins
    k_bp1 = int(t_bp // 900) + 1
    k_bp2 = int(t_bp2 // 900) + 1
    assert abs(u_bar_900[k_bp1] - analytic_900[k_bp1]) < 1.0e-13
    assert abs(u_bar_900[k_bp2] - analytic_900[k_bp2]) < 1.0e-13

    # Exact 4-step telescoping hourly coarsening (900 s -> 3600 s)
    u_bar_3600 = coarsen_quadrature_telescoping(u_bar_900, factor=4)
    assert u_bar_3600.shape == (241,)
    assert u_bar_3600[0] == pytest.approx(piecewise_cubic_step(0.0), rel=0.0, abs=1.0e-15)

    # Compare against both direct 3600 s analytic integral AND direct 3600 s GL-16 quadrature
    t_3600 = coarsen_instantaneous(t_float, factor=4)
    assert t_3600.shape == (241,)
    assert t_3600[0] == 0.0 and t_3600[-1] == 864_000.0

    analytic_3600 = np.empty(241, dtype=np.float64)
    analytic_3600[0] = piecewise_cubic_step(0.0)
    for m in range(1, 241):
        analytic_3600[m] = _analytic_integral(t_3600[m - 1], t_3600[m]) / 3600.0

    rel_err_3600_vs_analytic = np.abs(u_bar_3600 - analytic_3600) / np.maximum(
        np.abs(analytic_3600), 1.0
    )
    max_err_3600 = float(np.max(rel_err_3600_vs_analytic))
    assert max_err_3600 < 1.0e-14, (
        f"4-step telescoping mean vs analytic 3600 s integral max rel error {max_err_3600:.3e} >= 1e-14"
    )

    direct_3600 = compute_backward_interval_quadrature(
        piecewise_cubic_step, t_3600, breakpoints_s=bps, order=16
    )
    rel_err_telescoping = np.abs(u_bar_3600 - direct_3600) / np.maximum(np.abs(direct_3600), 1.0)
    assert float(np.max(rel_err_telescoping)) < 1.0e-14

    # Verify single-interval integrate_piecewise_gl16 helper directly
    val_single = integrate_piecewise_gl16(piecewise_cubic_step, 48.0 * 3600.0, 49.0 * 3600.0, bps)
    val_exact = _analytic_integral(48.0 * 3600.0, 49.0 * 3600.0)
    assert abs(val_single - val_exact) / abs(val_exact) < 1.0e-14

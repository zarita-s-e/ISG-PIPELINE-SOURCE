"""Continuous v4.1 event synthesis, C^2 S-curve ramps & Two-Scale thermal boundary builder.

Implements SPEC-DG-V4.1 Sections 2 (FIX-02), 4.2, and 5.2:
- All 6 active operational event families over the 192 h dynamic horizon (48 h .. 240 h):
    step_change, ramp_transition, packing_unpacking, maintenance_intervention,
    compressor_trip_recovery, diurnal_demand_swing
- Explicit OOD & control event types (no silent fallback to steady holds; unknown
  event_type raises ValueError):
    ood_amplitude, ood_corner_mhe, ood_functional, custom_callable, steady_control
- C^2 cosine-filleted S-curve ramp transitions honoring [0.25 h, 24.0 h] directly with
  ZERO 1.0 h clamp (FIX-02). With default corner fraction alpha = 0.03:
    * s(0)=0, s'(0)=s''(0)=0, s(0.5)=0.5, s(1)=1, s'(1)=s''(1)=0
    * 10% -> 90% rise time on a 12.0 h ramp = 9.312 h in [9.0, 11.5] h (T-02)
- Strict 48 h steady calibration prefix (`is_steady_prefix=True`) with exact C^1 sin^2
  blend over [48 h, 49 h] into dynamic Two-Scale thermal cycles and scheduled events;
  for `is_steady_prefix=False`, smooth C^1 sin^2 onset over [2 h, 3 h] into dynamic
  pre-event history over (2 h, 48 h] followed by the main event on (48 h, 240 h].
- Exposes exact sorted breakpoints `breakpoints_s` for machine-precision GL-16 splitting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from numba import njit
import numpy as np
from scipy.fft import dct

from engine.boundary_conditions import eval_boundary_over_times
from engine.data_structures import BoundaryConditions
from engine.thermal_model import (
    TwoScaleThermalConfig,
    TwoScaleThermalModel,
    TwoScaleThermalParams,
)

SECONDS_PER_HOUR: float = 3600.0
DEFAULT_TOTAL_DURATION_H: float = 240.0
DEFAULT_STEADY_PREFIX_H: float = 48.0
DEFAULT_BLEND_DURATION_H: float = 1.0
DEFAULT_SCURVE_CORNER_FRAC: float = 0.03
MIN_RAMP_H: float = 0.25
MAX_RAMP_H: float = 24.0
DEFAULT_T_IN_NOMINAL_K: float = 319.15
DEFAULT_T_OUT_NOMINAL_K: float = 291.01

ACTIVE_EVENT_FAMILIES: Tuple[str, ...] = (
    "step_change",
    "ramp_transition",
    "packing_unpacking",
    "maintenance_intervention",
    "compressor_trip_recovery",
    "diurnal_demand_swing",
)

OOD_EVENT_TYPES: Tuple[str, ...] = (
    "ood_amplitude",
    "ood_corner_mhe",
    "ood_functional",
    "custom_callable",
)

CONTROL_EVENT_TYPES: Tuple[str, ...] = ("steady_control",)

VALID_EVENT_TYPES: Tuple[str, ...] = (
    ACTIVE_EVENT_FAMILIES + OOD_EVENT_TYPES + CONTROL_EVENT_TYPES
)

VALID_V4_THERMAL_MODES: Tuple[str, ...] = (
    "pchip_instant",
    "pchip_damped_buried",
    "isothermal_const",
)

_SCALAR_TYPES = (int, float, np.floating, np.integer)


# ==============================================================================
# C^2 S-Curve Primitives (Honors [0.25 h, 24.0 h], ZERO 1.0 h clamp)
# ==============================================================================


def scurve_unit(
    u: Union[float, np.ndarray],
    corner_frac: float = DEFAULT_SCURVE_CORNER_FRAC,
) -> Union[float, np.ndarray]:
    """Evaluate C^2 cosine-filleted S-curve s(u) on R with s(u<=0)=0, s(u>=1)=1.

    On [0, alpha]:        s'(u) = v * sin^2(pi * u / (2 * alpha))
    On [alpha, 1-alpha]:  s'(u) = v = 1 / (1 - alpha)
    On [1-alpha, 1]:      s'(u) = v * sin^2(pi * (1 - u) / (2 * alpha))

    Properties:
    - C^2-continuous everywhere on R: s'(0)=s''(0)=s'(1)=s''(1)=0.
    - Exact midpoint symmetry: s(0.5) = 0.5.
    - For alpha = 0.03: 10% -> 90% rise fraction = 0.8 - 0.8*0.03 = 0.776,
      giving 9.312 h on a 12.0 h ramp (strictly inside [9.0, 11.5] h).
    """
    alpha = float(corner_frac)
    if not (0.0 < alpha <= 0.5):
        raise ValueError(f"corner_frac must be in (0, 0.5], got {corner_frac}")
    v = 1.0 / (1.0 - alpha)

    if isinstance(u, _SCALAR_TYPES) or np.ndim(u) == 0:
        uf = float(u)
        if uf <= 0.0:
            return 0.0
        if uf >= 1.0:
            return 1.0
        if uf < alpha:
            return 0.5 * v * (uf - (alpha / math.pi) * math.sin(math.pi * uf / alpha))
        if uf <= 1.0 - alpha:
            return v * (uf - 0.5 * alpha)
        r = 1.0 - uf
        return 1.0 - 0.5 * v * (r - (alpha / math.pi) * math.sin(math.pi * r / alpha))

    u_arr = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u_arr, dtype=np.float64)
    lo = u_arr <= 0.0
    hi = u_arr >= 1.0
    left = (u_arr > 0.0) & (u_arr < alpha)
    mid = (u_arr >= alpha) & (u_arr <= 1.0 - alpha)
    right = (u_arr > 1.0 - alpha) & (u_arr < 1.0)

    out[lo] = 0.0
    out[hi] = 1.0
    if np.any(left):
        ul = u_arr[left]
        out[left] = 0.5 * v * (ul - (alpha / math.pi) * np.sin(math.pi * ul / alpha))
    if np.any(mid):
        out[mid] = v * (u_arr[mid] - 0.5 * alpha)
    if np.any(right):
        r = 1.0 - u_arr[right]
        out[right] = 1.0 - 0.5 * v * (r - (alpha / math.pi) * np.sin(math.pi * r / alpha))
    return out


def scurve_unit_deriv(
    u: Union[float, np.ndarray],
    corner_frac: float = DEFAULT_SCURVE_CORNER_FRAC,
) -> Union[float, np.ndarray]:
    """Exact analytic derivative ds/du of `scurve_unit` (C^1-smooth, continuous on R)."""
    alpha = float(corner_frac)
    if not (0.0 < alpha <= 0.5):
        raise ValueError(f"corner_frac must be in (0, 0.5], got {corner_frac}")
    v = 1.0 / (1.0 - alpha)

    if isinstance(u, _SCALAR_TYPES) or np.ndim(u) == 0:
        uf = float(u)
        if uf <= 0.0 or uf >= 1.0:
            return 0.0
        if uf < alpha:
            s = math.sin(0.5 * math.pi * uf / alpha)
            return v * s * s
        if uf <= 1.0 - alpha:
            return v
        s = math.sin(0.5 * math.pi * (1.0 - uf) / alpha)
        return v * s * s

    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr, dtype=np.float64)
    left = (u_arr > 0.0) & (u_arr < alpha)
    mid = (u_arr >= alpha) & (u_arr <= 1.0 - alpha)
    right = (u_arr > 1.0 - alpha) & (u_arr < 1.0)

    if np.any(left):
        s = np.sin(0.5 * math.pi * u_arr[left] / alpha)
        out[left] = v * s * s
    if np.any(mid):
        out[mid] = v
    if np.any(right):
        s = np.sin(0.5 * math.pi * (1.0 - u_arr[right]) / alpha)
        out[right] = v * s * s
    return out


# ==============================================================================
# Picklable Continuous Boundary Callables (Scalar + Vectorized + Breakpoints)
# ==============================================================================


class ConstCallable:
    """Picklable constant boundary callable with zero derivative."""

    def __init__(self, value: float) -> None:
        self.value = float(value)
        self.breakpoints_s: Tuple[float, ...] = ()

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            return self.value
        return np.full(np.shape(t), self.value, dtype=np.float64)

    def derivative(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            return 0.0
        return np.zeros(np.shape(t), dtype=np.float64)


class PiecewiseSCurveCallable:
    """Superposition of chronological/overlapping C^2 S-curve transitions.

    Evaluates:
        f(t) = base_value + sum_m delta_m * scurve_unit((t - t_start_m) / dur_m)

    Every transition is C^2-smooth everywhere with exact analytic derivative
    `derivative(t)` and exact piecewise-analytic knots `breakpoints_s` for GL-16.
    """

    def __init__(
        self,
        base_value: float,
        transitions: Sequence[Tuple[float, float, float]],
        *,
        corner_frac: float = DEFAULT_SCURVE_CORNER_FRAC,
    ) -> None:
        """
        Parameters
        ----------
        base_value : float
            Constant value at t <= min(t_start_s).
        transitions : sequence of (t_start_s, duration_s, delta_value)
            Each tuple defines an additive C^2 S-curve transition of amplitude
            `delta_value` starting at `t_start_s` over duration `duration_s` [s].
        corner_frac : float, default=0.03
            Corner fillet fraction alpha in (0, 0.5].
        """
        self.base_value = float(base_value)
        self.corner_frac = float(corner_frac)
        cleaned: List[Tuple[float, float, float]] = []
        bps: List[float] = []
        for t_s, dur_s, delta in transitions:
            ts = float(t_s)
            ds = float(dur_s)
            dv = float(delta)
            if abs(dv) == 0.0:
                continue
            if ds <= 0.0:
                raise ValueError(f"Transition duration_s must be positive, got {ds}")
            cleaned.append((ts, ds, dv))
            bps.extend(
                (
                    ts,
                    ts + self.corner_frac * ds,
                    ts + (1.0 - self.corner_frac) * ds,
                    ts + ds,
                )
            )

        self.transitions: Tuple[Tuple[float, float, float], ...] = tuple(cleaned)
        self._t_starts = np.array([tr[0] for tr in cleaned], dtype=np.float64)
        self._durs = np.array([tr[1] for tr in cleaned], dtype=np.float64)
        self._deltas = np.array([tr[2] for tr in cleaned], dtype=np.float64)
        self.breakpoints_s: Tuple[float, ...] = tuple(sorted(set(bps)))

    @classmethod
    def from_waypoints_hr(
        cls,
        base_value: float,
        waypoints: Sequence[Tuple[float, float, float]],
        *,
        corner_frac: float = DEFAULT_SCURVE_CORNER_FRAC,
    ) -> "PiecewiseSCurveCallable":
        """Build from chronological `(t_start_hr, ramp_duration_hr, target_value)` tuples."""
        transitions: List[Tuple[float, float, float]] = []
        curr = float(base_value)
        for t_hr, ramp_hr, target in waypoints:
            tgt = float(target)
            dv = tgt - curr
            if abs(dv) > 0.0:
                transitions.append(
                    (float(t_hr) * SECONDS_PER_HOUR, float(ramp_hr) * SECONDS_PER_HOUR, dv)
                )
            curr = tgt
        return cls(base_value=base_value, transitions=transitions, corner_frac=corner_frac)

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            val = self.base_value
            for ts, ds, dv in self.transitions:
                if tf <= ts:
                    continue
                if tf >= ts + ds:
                    val += dv
                else:
                    val += dv * float(scurve_unit((tf - ts) / ds, self.corner_frac))
            return float(val)

        t_arr = np.asarray(t, dtype=np.float64)
        out = np.full(t_arr.shape, self.base_value, dtype=np.float64)
        for ts, ds, dv in self.transitions:
            u = (t_arr - ts) / ds
            out = out + dv * np.asarray(scurve_unit(u, self.corner_frac), dtype=np.float64)
        return out

    def derivative(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Exact analytic time derivative df/dt [units/s]."""
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            acc = 0.0
            for ts, ds, dv in self.transitions:
                if ts < tf < ts + ds:
                    acc += (dv / ds) * float(scurve_unit_deriv((tf - ts) / ds, self.corner_frac))
            return float(acc)

        t_arr = np.asarray(t, dtype=np.float64)
        out = np.zeros(t_arr.shape, dtype=np.float64)
        for ts, ds, dv in self.transitions:
            u = (t_arr - ts) / ds
            out = out + (dv / ds) * np.asarray(
                scurve_unit_deriv(u, self.corner_frac), dtype=np.float64
            )
        return out


@njit(cache=True)
def _eval_clenshaw_scalar(t_s: float, coeffs: np.ndarray, t_end_s: float) -> float:
    """C^inf Clenshaw cosine-series evaluation in O(M) scalar ops (zero allocations)."""
    tf = 0.0 if t_s < 0.0 else (t_end_s if t_s > t_end_s else t_s)
    theta = (math.pi / t_end_s) * tf
    c2 = 2.0 * math.cos(theta)
    b1 = 0.0
    b2 = 0.0
    for k in range(coeffs.size - 1, 0, -1):
        b0 = coeffs[k] + c2 * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs[0] + math.cos(theta) * b1 - b2


@njit(cache=True)
def _eval_clenshaw_array(
    t_arr: np.ndarray,
    coeffs: np.ndarray,
    t_end_s: float,
    base_val: float,
    blend_start_s: float,
    blend_dur_s: float,
) -> np.ndarray:
    """Vectorized C^inf DCT + C^1 sin^2 onset blend evaluation."""
    n = t_arr.size
    out = np.empty(n, dtype=np.float64)
    scale = math.pi / t_end_s
    b_end = blend_start_s + blend_dur_s
    m = coeffs.size
    for i in range(n):
        tf = t_arr[i]
        if tf <= blend_start_s:
            out[i] = base_val
            continue
        tc = 0.0 if tf < 0.0 else (t_end_s if tf > t_end_s else tf)
        theta = scale * tc
        c2 = 2.0 * math.cos(theta)
        b1 = 0.0
        b2 = 0.0
        for k in range(m - 1, 0, -1):
            b0 = coeffs[k] + c2 * b1 - b2
            b2 = b1
            b1 = b0
        val = coeffs[0] + math.cos(theta) * b1 - b2
        if tf >= b_end:
            out[i] = val
        else:
            s = math.sin(0.5 * math.pi * (tf - blend_start_s) / blend_dur_s)
            out[i] = base_val + (s * s) * (val - base_val)
    return out


class SmoothDCTThermalCallable:
    """Picklable C^inf DCT-projected Two-Scale thermal callable with exact C^1 sin^2 blend.

    Eliminates hourly CubicSpline 3rd-derivative knot discontinuities that force 5th-order
    BDF step rejections while preserving the exact Two-Scale seasonal, diurnal (24h+12h),
    and synoptic inlet-outlet covariance structure and strict corridor containment.
    """

    def __init__(
        self,
        base_value: float,
        coeffs: np.ndarray,
        t_end_s: float,
        blend_start_s: float,
        blend_duration_s: float = SECONDS_PER_HOUR,
    ) -> None:
        self.base_value = float(base_value)
        self.coeffs = np.ascontiguousarray(coeffs, dtype=np.float64)
        self.t_end_s = float(t_end_s)
        self.blend_start_s = float(blend_start_s)
        self.blend_duration_s = max(float(blend_duration_s), 1.0)
        self.breakpoints_s: Tuple[float, ...] = (
            self.blend_start_s,
            self.blend_start_s + self.blend_duration_s,
        )

    @classmethod
    def from_series(
        cls,
        values_K: np.ndarray,
        *,
        base_value: float,
        t_end_s: float,
        blend_start_s: float,
        blend_duration_s: float = SECONDS_PER_HOUR,
        n_modes: int = 24,
        t_min_K: Optional[float] = None,
        t_max_K: Optional[float] = None,
    ) -> "SmoothDCTThermalCallable":
        arr = np.asarray(values_K, dtype=np.float64).ravel()
        n = arr.size
        if n < 2:
            return cls(base_value, np.array([base_value], dtype=np.float64), t_end_s, blend_start_s, blend_duration_s)
        c = dct(arr, type=1) / float(n - 1)
        c[0] *= 0.5
        c[-1] *= 0.5
        m = min(int(n_modes), n)
        c_trunc = np.ascontiguousarray(c[:m], dtype=np.float64)
        # Ensure zero Gibbs overshoot outside corridor bounds
        if t_min_K is not None and t_max_K is not None:
            t_probe = np.linspace(0.0, t_end_s, 481)
            v_probe = _eval_clenshaw_array(t_probe, c_trunc, t_end_s, base_value, -1.0, 1.0)
            dv = v_probe - base_value
            max_up = max(float(t_max_K) - base_value - 0.05, 0.1)
            max_dn = max(base_value - float(t_min_K) - 0.05, 0.1)
            scale_up = max_up / float(np.max(dv)) if float(np.max(dv)) > max_up else 1.0
            scale_dn = max_dn / float(-np.min(dv)) if float(np.min(dv)) < -max_dn else 1.0
            shrink = min(1.0, scale_up, scale_dn)
            if shrink < 1.0:
                c_trunc[0] = base_value + shrink * (c_trunc[0] - base_value)
                c_trunc[1:] *= shrink
        return cls(
            base_value=base_value,
            coeffs=c_trunc,
            t_end_s=t_end_s,
            blend_start_s=blend_start_s,
            blend_duration_s=blend_duration_s,
        )

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            t0 = self.blend_start_s
            if tf <= t0:
                return self.base_value
            v = float(_eval_clenshaw_scalar(tf, self.coeffs, self.t_end_s))
            t1 = t0 + self.blend_duration_s
            if tf >= t1:
                return v
            s = math.sin(0.5 * math.pi * (tf - t0) / self.blend_duration_s)
            return self.base_value + (s * s) * (v - self.base_value)
        t_arr = np.ascontiguousarray(np.asarray(t, dtype=np.float64).ravel())
        out = _eval_clenshaw_array(
            t_arr,
            self.coeffs,
            self.t_end_s,
            self.base_value,
            self.blend_start_s,
            self.blend_duration_s,
        )
        return out.reshape(np.shape(t))


class Sin2BlendedCallable:
    """Exact C^1 sin^2 onset blend from a constant prefix into a dynamic callable.

        w(t) = sin^2( (pi / 2) * clip((t - blend_start_s) / blend_duration_s, 0, 1) )
        f(t) = base_value + w(t) * (dynamic_func(t) - base_value)

    Identically equals `base_value` with df/dt == 0 for all t <= blend_start_s.
    """

    def __init__(
        self,
        base_value: float,
        dynamic_func: Callable[[Any], Any],
        blend_start_s: float,
        blend_duration_s: float = SECONDS_PER_HOUR,
        extra_breakpoints_s: Iterable[float] = (),
    ) -> None:
        self.base_value = float(base_value)
        self.dynamic_func = dynamic_func
        self.blend_start_s = float(blend_start_s)
        self.blend_duration_s = max(float(blend_duration_s), 1.0)
        bps = [self.blend_start_s, self.blend_start_s + self.blend_duration_s]
        bps.extend(float(x) for x in extra_breakpoints_s)
        dyn_bps = getattr(dynamic_func, "breakpoints_s", ())
        bps.extend(float(x) for x in dyn_bps)
        self.breakpoints_s: Tuple[float, ...] = tuple(sorted(set(bps)))

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        t0 = self.blend_start_s
        dur = self.blend_duration_s
        t1 = t0 + dur

        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            if tf <= t0:
                return self.base_value
            dyn = float(self.dynamic_func(tf))
            if tf >= t1:
                return dyn
            s = math.sin(0.5 * math.pi * (tf - t0) / dur)
            return self.base_value + (s * s) * (dyn - self.base_value)

        t_arr = np.asarray(t, dtype=np.float64)
        out = np.full(t_arr.shape, self.base_value, dtype=np.float64)
        active = t_arr > t0
        if not np.any(active):
            return out
        ta = t_arr[active]
        dyn = eval_boundary_over_times(self.dynamic_func, ta)
        u = np.clip((ta - t0) / dur, 0.0, 1.0)
        w = np.sin(0.5 * math.pi * u) ** 2
        out[active] = self.base_value + w * (dyn - self.base_value)
        return out


class DiurnalFlowCallable:
    """Smooth 24h + 12h + multi-day harmonic flow modulation with C^1 sin^2 onset."""

    def __init__(
        self,
        base_value: float,
        amp_24h: float,
        amp_12h: float,
        amp_72h: float,
        phase_24h_rad: float,
        phase_12h_rad: float,
        phase_72h_rad: float,
        onset_start_s: float,
        onset_duration_s: float = SECONDS_PER_HOUR,
        taper_end_s: Optional[float] = None,
        taper_end_duration_s: float = 2.0 * SECONDS_PER_HOUR,
    ) -> None:
        self.base_value = float(base_value)
        self.amp_24h = float(amp_24h)
        self.amp_12h = float(amp_12h)
        self.amp_72h = float(amp_72h)
        self.phase_24h_rad = float(phase_24h_rad)
        self.phase_12h_rad = float(phase_12h_rad)
        self.phase_72h_rad = float(phase_72h_rad)
        self.onset_start_s = float(onset_start_s)
        self.onset_duration_s = max(float(onset_duration_s), 1.0)
        self.taper_end_s = None if taper_end_s is None else float(taper_end_s)
        self.taper_end_duration_s = max(float(taper_end_duration_s), 1.0)

        bps = [self.onset_start_s, self.onset_start_s + self.onset_duration_s]
        if self.taper_end_s is not None:
            bps.extend([self.taper_end_s - self.taper_end_duration_s, self.taper_end_s])
        self.breakpoints_s: Tuple[float, ...] = tuple(sorted(set(bps)))

    def _raw_osc(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        t_h = t_s / SECONDS_PER_HOUR
        w24 = 2.0 * math.pi / 24.0
        w12 = 2.0 * math.pi / 12.0
        w72 = 2.0 * math.pi / 72.0
        if isinstance(t_s, _SCALAR_TYPES) or np.ndim(t_s) == 0:
            return (
                self.amp_24h * math.sin(w24 * t_h + self.phase_24h_rad)
                + self.amp_12h * math.sin(w12 * t_h + self.phase_12h_rad)
                + self.amp_72h * math.sin(w72 * t_h + self.phase_72h_rad)
            )
        return (
            self.amp_24h * np.sin(w24 * t_h + self.phase_24h_rad)
            + self.amp_12h * np.sin(w12 * t_h + self.phase_12h_rad)
            + self.amp_72h * np.sin(w72 * t_h + self.phase_72h_rad)
        )

    def _envelope(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        t0 = self.onset_start_s
        dur = self.onset_duration_s
        if isinstance(t_s, _SCALAR_TYPES) or np.ndim(t_s) == 0:
            tf = float(t_s)
            if tf <= t0:
                return 0.0
            if tf < t0 + dur:
                s = math.sin(0.5 * math.pi * (tf - t0) / dur)
                w = s * s
            else:
                w = 1.0
            if self.taper_end_s is not None:
                te = self.taper_end_s
                td = self.taper_end_duration_s
                if tf >= te:
                    return 0.0
                if tf > te - td:
                    s2 = math.sin(0.5 * math.pi * (te - tf) / td)
                    w *= s2 * s2
            return w

        t_arr = np.asarray(t_s, dtype=np.float64)
        u_on = np.clip((t_arr - t0) / dur, 0.0, 1.0)
        w = np.sin(0.5 * math.pi * u_on) ** 2
        if self.taper_end_s is not None:
            te = self.taper_end_s
            td = self.taper_end_duration_s
            u_off = np.clip((te - t_arr) / td, 0.0, 1.0)
            w = w * (np.sin(0.5 * math.pi * u_off) ** 2)
        return w

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            w = float(self._envelope(float(t)))
            if w == 0.0:
                return self.base_value
            return self.base_value + w * float(self._raw_osc(float(t)))
        t_arr = np.asarray(t, dtype=np.float64)
        w = np.asarray(self._envelope(t_arr), dtype=np.float64)
        return self.base_value + w * np.asarray(self._raw_osc(t_arr), dtype=np.float64)


class SumOffsetFlowCallable:
    """Picklable additive combination `base + (f1(t) - base) + (f2(t) - base)`."""

    def __init__(
        self,
        base_value: float,
        primary_func: Callable[[Any], Any],
        secondary_func: Callable[[Any], Any],
    ) -> None:
        self.base_value = float(base_value)
        self.primary_func = primary_func
        self.secondary_func = secondary_func
        bps = list(getattr(primary_func, "breakpoints_s", ()))
        bps.extend(getattr(secondary_func, "breakpoints_s", ()))
        self.breakpoints_s: Tuple[float, ...] = tuple(sorted(set(float(x) for x in bps)))

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            tf = float(t)
            return float(self.primary_func(tf)) + float(self.secondary_func(tf)) - self.base_value
        t_arr = np.asarray(t, dtype=np.float64)
        v1 = eval_boundary_over_times(self.primary_func, t_arr)
        v2 = eval_boundary_over_times(self.secondary_func, t_arr)
        return v1 + v2 - self.base_value


class CustomWaveformEndpointCallable:
    """Picklable adapter exposing `.m_in(t)` or `.m_out(t)` of a `CoupledWaveformCallable`."""

    def __init__(self, waveform: Any, side: str) -> None:
        if side not in ("inlet", "outlet"):
            raise ValueError(f"side must be 'inlet' or 'outlet', got {side!r}")
        self.waveform = waveform
        self.side = side
        self.breakpoints_s: Tuple[float, ...] = tuple(
            sorted(set(float(x) for x in getattr(waveform, "breakpoints_s", ())))
        )

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        fn = self.waveform.m_in if self.side == "inlet" else self.waveform.m_out
        if isinstance(t, _SCALAR_TYPES) or np.ndim(t) == 0:
            return float(fn(float(t)))
        return eval_boundary_over_times(fn, np.asarray(t, dtype=np.float64))


# ==============================================================================
# Scenario Boundary Bundle & Spec Extraction Helpers
# ==============================================================================


@dataclass
class ScenarioBoundaryBundle:
    """Complete continuous boundary package for a v4.1 Phase-1 scenario."""

    bc: BoundaryConditions
    breakpoints_s: Tuple[float, ...]
    event_type: str
    is_steady_prefix: bool
    steady_prefix_h: float
    total_duration_h: float
    thermal_mode: str
    T_in_base_K: float
    T_out_base_K: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    """Read attribute or dict key from a ScenarioSpec / dict uniformly."""
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


def resolve_event_type(scenario_spec: Any) -> str:
    """Resolve `event_type` (or fallback `event_family`) and validate exhaustively."""
    ev = _spec_get(scenario_spec, "event_type", None)
    if ev is None or ev == "":
        ev = _spec_get(scenario_spec, "event_family", None)
    if not isinstance(ev, str) or not ev:
        raise ValueError(
            f"ScenarioSpec must specify a non-empty string event_type/event_family, got {ev!r}."
        )
    if ev not in VALID_EVENT_TYPES:
        raise ValueError(
            f"Unrecognized event_type {ev!r}. Expected one of {VALID_EVENT_TYPES}."
        )
    return ev


def _derive_rng_physics(scenario_spec: Any) -> np.random.Generator:
    """Derive deterministic `rng_physics` stream from ScenarioSpec seed metadata."""
    seed_int = _spec_get(scenario_spec, "seed_int", None)
    if seed_int is None:
        seed_hex = _spec_get(scenario_spec, "seed_hex", None)
        if seed_hex:
            seed_int = int(str(seed_hex), 16)
        else:
            seed_int = int(_spec_get(scenario_spec, "seed", 42))
    child_seeds = np.random.SeedSequence(int(seed_int)).spawn(3)
    return np.random.default_rng(child_seeds[0])


def _compute_hydraulic_headroom(
    m_ss: float,
    p_anchor_bar: float,
    p_out_steady_bar: Optional[float],
    alpha_eps: float,
    k_c: float,
    m_max_feasible: Optional[float],
) -> Dict[str, float]:
    """Estimate conservative pressure & inventory margins for safe event sizing."""
    # Estimate outlet steady pressure if not pre-supplied by ScenarioSpec
    if p_out_steady_bar is None or not np.isfinite(p_out_steady_bar):
        # Approximate friction drop scaling: ~5.3 bar at m=113.3, P=71 bar, alpha_eps=1
        dp_est = 5.5 * float(alpha_eps) * (m_ss / 113.3) ** 2 * (70.0 / max(p_anchor_bar, 35.0))
        p_out_est = max(38.0, p_anchor_bar - dp_est)
    else:
        p_out_est = float(p_out_steady_bar)

    # Pipeline volumetric capacitance C_tot ~ 4.2e5 * k_c kg/bar
    c_tot_kg_per_bar = 4.2e5 * float(k_c)
    down_bar = max(p_out_est - 22.0, 5.0)
    up_bar = max(92.0 - p_anchor_bar, 5.0)

    m_cap = float(m_max_feasible) if (m_max_feasible is not None and np.isfinite(m_max_feasible)) else 135.0
    m_cap = max(m_cap, m_ss + 5.0)
    m_floor = 25.0

    return {
        "p_out_est_bar": p_out_est,
        "down_bar": down_bar,
        "up_bar": up_bar,
        "max_draft_kg": 0.45 * c_tot_kg_per_bar * down_bar,
        "max_pack_kg": 0.45 * c_tot_kg_per_bar * up_bar,
        "m_upper": min(145.0, m_cap + 6.0),
        "m_lower": m_floor,
    }


def _build_thermal_callables(
    *,
    thermal_mode: str,
    T_in_base_K: float,
    T_out_base_K: float,
    alpha_T_diurnal: float,
    total_duration_h: float,
    blend_start_h: float,
    blend_duration_h: float,
    rng_physics: np.random.Generator,
    event_params: Dict[str, Any],
) -> Tuple[
    Callable[[Any], Any],
    Callable[[Any], Any],
    Optional[Callable[[Any], Any]],
    Optional[Callable[[Any], Any]],
    List[float],
]:
    """Construct continuous thermal BCs honoring thermal_mode & C^1 sin^2 onset blend."""
    if thermal_mode not in VALID_V4_THERMAL_MODES:
        raise ValueError(
            f"Unsupported thermal_mode {thermal_mode!r}. Expected one of {VALID_V4_THERMAL_MODES}."
        )

    if thermal_mode == "isothermal_const":
        return (
            ConstCallable(T_in_base_K),
            ConstCallable(T_out_base_K),
            None,
            None,
            [],
        )

    base_params = TwoScaleThermalParams.default_trunkline()
    scale_d = float(alpha_T_diurnal)
    params = TwoScaleThermalParams(
        mu_in_K=float(T_in_base_K),
        mu_out_K=float(T_out_base_K),
        inlet_harm=tuple(scale_d * float(c) for c in base_params.inlet_harm),
        outlet_harm=tuple(scale_d * float(c) for c in base_params.outlet_harm),
        tau_syn_hr=base_params.tau_syn_hr,
        lambda_in_K=base_params.lambda_in_K,
        lambda_out_K=base_params.lambda_out_K,
        tau_loc_in_hr=base_params.tau_loc_in_hr,
        tau_loc_out_hr=base_params.tau_loc_out_hr,
        sigma_u_in_K=base_params.sigma_u_in_K,
        sigma_u_out_K=base_params.sigma_u_out_K,
        obs_noise_in_K=base_params.obs_noise_in_K,
        obs_noise_out_K=base_params.obs_noise_out_K,
        kalman_q_scale=base_params.kalman_q_scale,
    )

    # Corridor half-widths keep diurnal/synoptic breathing strictly < 2.50% (Gate B.2)
    # and well inside the PVT lookup domain [230 K, 350 K] even at dT_season = +/- 8 K.
    half_in = float(event_params.get("thermal_corridor_half_in_K", 7.5))
    half_out = float(event_params.get("thermal_corridor_half_out_K", 3.8))
    t_in_min = max(240.0, float(T_in_base_K) - half_in)
    t_in_max = min(345.0, float(T_in_base_K) + half_in)
    t_out_min = max(240.0, float(T_out_base_K) - half_out)
    t_out_max = min(345.0, float(T_out_base_K) + half_out)

    start_hour = float(event_params.get("thermal_start_hour", rng_physics.uniform(0.0, 24.0)))
    stoch_scale = float(event_params.get("thermal_stochastic_scale", 0.85))
    thermal_seed = int(rng_physics.integers(0, 2**31 - 1))

    # Generate stationary TwoScale trajectory and wrap with exact C^1 sin^2 onset blend
    cfg = TwoScaleThermalConfig(
        t_end_hr=float(total_duration_h) + 1.0,
        dt_hr=1.0,
        T_in_min_K=t_in_min,
        T_in_max_K=t_in_max,
        T_out_min_K=t_out_min,
        T_out_max_K=t_out_max,
        start_hour=start_hour,
        steady_prefix_hr=0.0,
        ramp_duration_hr=1.0,
        stochastic_scale=stoch_scale,
        seed=thermal_seed,
        center_to_corridor=False,
    )
    traj = TwoScaleThermalModel(params=params).generate(cfg)

    b_start_s = float(blend_start_h) * SECONDS_PER_HOUR
    b_dur_s = max(float(blend_duration_h), 0.25) * SECONDS_PER_HOUR
    t_end_s = float(traj.t_sec[-1])
    n_dct_modes = int(event_params.get("thermal_dct_modes", 22))

    T_in_fn = SmoothDCTThermalCallable.from_series(
        traj.T_in_K,
        base_value=T_in_base_K,
        t_end_s=t_end_s,
        blend_start_s=b_start_s,
        blend_duration_s=b_dur_s,
        n_modes=n_dct_modes,
        t_min_K=t_in_min,
        t_max_K=t_in_max,
    )
    T_out_fn = SmoothDCTThermalCallable.from_series(
        traj.T_out_K,
        base_value=T_out_base_K,
        t_end_s=t_end_s,
        blend_start_s=b_start_s,
        blend_duration_s=b_dur_s,
        n_modes=n_dct_modes,
        t_min_K=t_out_min,
        t_max_K=t_out_max,
    )
    T_in_syn_fn = (
        SmoothDCTThermalCallable.from_series(
            traj.T_in_synoptic_K,
            base_value=T_in_base_K,
            t_end_s=t_end_s,
            blend_start_s=b_start_s,
            blend_duration_s=b_dur_s,
            n_modes=max(12, n_dct_modes // 2),
            t_min_K=t_in_min,
            t_max_K=t_in_max,
        )
        if thermal_mode == "pchip_damped_buried"
        else None
    )
    T_out_syn_fn = (
        SmoothDCTThermalCallable.from_series(
            traj.T_out_synoptic_K,
            base_value=T_out_base_K,
            t_end_s=t_end_s,
            blend_start_s=b_start_s,
            blend_duration_s=b_dur_s,
            n_modes=max(12, n_dct_modes // 2),
            t_min_K=t_out_min,
            t_max_K=t_out_max,
        )
        if thermal_mode == "pchip_damped_buried"
        else None
    )
    return T_in_fn, T_out_fn, T_in_syn_fn, T_out_syn_fn, [b_start_s, b_start_s + b_dur_s]


def _build_dynamic_prehistory(
    *,
    m_ss: float,
    history_pattern: str,
    prefix_end_h: float,
    headroom: Dict[str, float],
    rng: np.random.Generator,
) -> Tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """Build smooth zero-net-drift dynamic pre-event flow excitation on (2 h, prefix_end_h].

    Active ONLY when `is_steady_prefix == False` so non-steady-prefix scenarios have
    a(tau) > 1e-9 bar^2/s^2 across [12 h, 48 h] lookbacks while returning smoothly to
    `m_ss` at `t = prefix_end_h` (48 h) with minimal BDF step count and zero runaway.
    """
    sign = 1.0 if (headroom["up_bar"] >= headroom["down_bar"] and rng.random() < 0.55) else -1.0
    max_up = max(8.0, headroom["m_upper"] - m_ss)
    max_dn = max(8.0, m_ss - headroom["m_lower"])
    amp_base = min(22.0, 0.24 * m_ss, max(10.0, min(headroom["down_bar"], headroom["up_bar"]) * 1.15))
    amp_r = float(rng.uniform(0.75 * amp_base, amp_base))
    amp_up = min(amp_r, max_up)
    amp_dn = min(amp_r, max_dn)
    amp = amp_up if sign > 0 else amp_dn

    t_end = float(prefix_end_h)
    if history_pattern in ("ramp", "slow_drift", "dynamic_ramp"):
        # Two wide C^2 cosine S-curves: steady excitation throughout [2 h, 46 h]
        t_hold_end = max(24.0, t_end - 20.0)
        in_fn = PiecewiseSCurveCallable.from_waypoints_hr(
            m_ss,
            [
                (2.0, 14.0, m_ss + sign * amp),
                (t_hold_end, 16.0, m_ss),
            ],
            corner_frac=0.50,
        )
        out_fn = PiecewiseSCurveCallable.from_waypoints_hr(
            m_ss,
            [
                (2.0, 14.0, float(np.clip(m_ss - 0.55 * sign * amp, headroom["m_lower"], headroom["m_upper"]))),
                (t_hold_end, 16.0, m_ss),
            ],
            corner_frac=0.50,
        )
        return in_fn, out_fn

    # Smooth balanced pack/draft oscillation (zero net inventory drift, ~80 BDF steps)
    amp_pos = min(amp_r, max_up)
    amp_neg = min(amp_r, max_dn)
    t_mid = max(18.0, 0.40 * t_end)
    t_ret = max(t_mid + 14.0, t_end - 12.0)
    in_fn = PiecewiseSCurveCallable.from_waypoints_hr(
        m_ss,
        [
            (2.0, 14.0, m_ss + (amp_pos if sign > 0 else -amp_neg)),
            (t_mid, 14.0, m_ss + (-amp_neg if sign > 0 else amp_pos)),
            (t_ret, 11.0, m_ss),
        ],
        corner_frac=0.50,
    )
    out_fn = PiecewiseSCurveCallable.from_waypoints_hr(
        m_ss,
        [
            (2.0, 14.0, float(np.clip(m_ss - 0.50 * (amp_pos if sign > 0 else -amp_neg), headroom["m_lower"], headroom["m_upper"]))),
            (t_mid, 14.0, float(np.clip(m_ss - 0.50 * (-amp_neg if sign > 0 else amp_pos), headroom["m_lower"], headroom["m_upper"]))),
            (t_ret, 11.0, m_ss),
        ],
        corner_frac=0.50,
    )
    return in_fn, out_fn


# ==============================================================================
# Main Exhaustive Event Dispatch Builder (SPEC-DG-V4.1 §4.2, FIX-01, FIX-02)
# ==============================================================================


def build_scenario_boundaries(
    scenario_spec: Any,
    rng_physics: Optional[np.random.Generator] = None,
) -> ScenarioBoundaryBundle:
    """Build continuous `BoundaryConditions` + exact GL-16 breakpoints for a v4.1 scenario.

    Dispatches exhaustively via `match/case` on `event_type` (FIX-01), honoring full
    `[0.25 h, 24.0 h]` C^2 S-curve ramp schedules with zero 1.0 h clamp (FIX-02).
    Raises `ValueError` on any unrecognized `event_type`.
    """
    event_type = resolve_event_type(scenario_spec)
    rng = _derive_rng_physics(scenario_spec) if rng_physics is None else rng_physics

    m_ss = float(_spec_get(scenario_spec, "m_ss_kg_s", 113.3))
    p_anchor_bar = float(_spec_get(scenario_spec, "p_anchor_bar", 65.0))
    p_out_steady_bar = _spec_get(scenario_spec, "p_out_steady_bar", None)
    alpha_eps = float(_spec_get(scenario_spec, "alpha_eps", 1.0))
    k_c = float(_spec_get(scenario_spec, "k_c", 1.0))
    dT_season_K = float(_spec_get(scenario_spec, "dT_season_K", 0.0))
    alpha_T_diurnal = float(_spec_get(scenario_spec, "alpha_T_diurnal", 1.0))
    m_max_feasible = _spec_get(scenario_spec, "m_max_feasible_kg_s", None)

    T_in_base_K = float(
        _spec_get(scenario_spec, "T_in_base_K", DEFAULT_T_IN_NOMINAL_K + dT_season_K)
    )
    T_out_base_K = float(
        _spec_get(scenario_spec, "T_out_base_K", DEFAULT_T_OUT_NOMINAL_K + dT_season_K)
    )

    total_duration_h = float(_spec_get(scenario_spec, "total_duration_h", DEFAULT_TOTAL_DURATION_H))
    steady_prefix_h = float(_spec_get(scenario_spec, "steady_prefix_h", DEFAULT_STEADY_PREFIX_H))
    is_steady_prefix = bool(_spec_get(scenario_spec, "is_steady_prefix", True))
    history_pattern = str(
        _spec_get(
            scenario_spec,
            "history_pattern",
            "steady_48h" if is_steady_prefix else "dynamic_oscillation",
        )
    )
    thermal_mode = str(_spec_get(scenario_spec, "thermal_mode", "pchip_instant"))
    event_params = dict(_spec_get(scenario_spec, "event_params", None) or {})
    # Use alpha=0.05 for long linear-with-fillets `ramp_transition` (exact 9.12h 10->90%
    # on a 12h ramp, T-02), and smooth zero-internal-knot cosine S-curve (alpha=0.50)
    # on crisp step/pack/maintenance/trip families for 2x fewer BDF steps.
    default_cf = 0.05 if event_type == "ramp_transition" else 0.50
    corner_frac = float(event_params.get("scurve_corner_frac", default_cf))

    headroom = _compute_hydraulic_headroom(
        m_ss=m_ss,
        p_anchor_bar=p_anchor_bar,
        p_out_steady_bar=p_out_steady_bar,
        alpha_eps=alpha_eps,
        k_c=k_c,
        m_max_feasible=m_max_feasible,
    )

    # Blend onset: [48h, 49h] for strict steady prefix; [2h, 3h] for dynamic pre-history
    t_blend_start_h = steady_prefix_h if is_steady_prefix else min(2.0, steady_prefix_h)
    T_in_fn, T_out_fn, T_in_syn_fn, T_out_syn_fn, thermal_bps = _build_thermal_callables(
        thermal_mode=thermal_mode,
        T_in_base_K=T_in_base_K,
        T_out_base_K=T_out_base_K,
        alpha_T_diurnal=alpha_T_diurnal,
        total_duration_h=total_duration_h,
        blend_start_h=t_blend_start_h,
        blend_duration_h=DEFAULT_BLEND_DURATION_H,
        rng_physics=rng,
        event_params=event_params,
    )

    # Horizon start for main dynamic events
    ev_anchor_h = steady_prefix_h
    meta: Dict[str, Any] = {"event_type": event_type, "corner_frac": corner_frac}

    def _safe_target(delta: float, lo: float = headroom["m_lower"], hi: float = headroom["m_upper"]) -> float:
        return float(np.clip(m_ss + delta, lo, hi))

    # --------------------------------------------------------------------------
    # Exhaustive match/case dispatch on event_type (FIX-01)
    # --------------------------------------------------------------------------
    match event_type:
        case "step_change":
            ramp_min = float(event_params.get("ramp_min_h", 0.75))
            ramp_max = float(event_params.get("ramp_max_h", 2.00))
            ramp_h = float(event_params.get("ramp_duration_h", rng.uniform(ramp_min, ramp_max)))
            t1_h = float(event_params.get("event_start_h", rng.uniform(ev_anchor_h + 0.5, ev_anchor_h + 3.5)))
            hold1_h = float(event_params.get("hold_duration_h", rng.uniform(16.0, 32.0)))

            # Choose direction biased toward larger pressure headroom
            prefer_up = headroom["up_bar"] > headroom["down_bar"]
            sign = 1.0 if (rng.random() < (0.65 if prefer_up else 0.35)) else -1.0
            amp = float(event_params.get("delta_m_kg_s", rng.uniform(12.0, min(32.0, 0.32 * m_ss))))
            dm1 = float(event_params["delta_m_kg_s"]) if "delta_m_kg_s" in event_params else (sign * amp)

            # Cap imbalance over hold1_h so cumulative linepack stays inside headroom
            max_imbal_kg = headroom["max_pack_kg"] if dm1 > 0 else headroom["max_draft_kg"]
            max_imbal_flow = max_imbal_kg / max((hold1_h + ramp_h) * SECONDS_PER_HOUR, 3600.0)
            dm_net = float(np.clip(abs(dm1), 8.0, max(10.0, min(abs(dm1), max_imbal_flow))))
            dm1_signed = math.copysign(dm_net, dm1)

            in_tgt1 = _safe_target(dm1_signed)
            out_follow = float(event_params.get("outlet_follow_frac", rng.uniform(0.25, 0.55)))
            out_tgt1 = _safe_target(dm1_signed * out_follow)

            # Synchronized second step restores mass balance smoothly at a new throughput
            t2_h = min(t1_h + ramp_h + hold1_h, total_duration_h - 36.0)
            in_tgt2 = _safe_target(-0.40 * dm1_signed)
            out_tgt2 = _safe_target(-0.40 * dm1_signed)

            m_in_main: Callable[[Any], Any] = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss,
                [
                    (t1_h, ramp_h, in_tgt1),
                    (t2_h, max(ramp_h, 1.5), in_tgt2),
                ],
                corner_frac=corner_frac,
            )
            m_out_main: Callable[[Any], Any] = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss,
                [
                    (t1_h, max(ramp_h, 0.75), out_tgt1),
                    (t2_h, max(ramp_h, 1.5), out_tgt2),
                ],
                corner_frac=corner_frac,
            )
            meta.update(
                {"t1_h": t1_h, "ramp_h": ramp_h, "in_tgt1": in_tgt1, "out_tgt1": out_tgt1}
            )

        case "ramp_transition":
            ramp_min = float(event_params.get("ramp_min_h", 3.0))
            ramp_max = float(event_params.get("ramp_max_h", MAX_RAMP_H))
            # FIX-02: NO 1.0 h clamp! Honor full [0.25 h, 24.0 h] directly.
            ramp_h = float(event_params.get("ramp_duration_h", rng.uniform(ramp_min, ramp_max)))
            ramp_h = float(np.clip(ramp_h, MIN_RAMP_H, MAX_RAMP_H))
            t1_h = float(event_params.get("event_start_h", rng.uniform(ev_anchor_h + 0.5, ev_anchor_h + 3.0)))

            if "delta_m_kg_s" in event_params:
                dm = float(event_params["delta_m_kg_s"])
            else:
                sign = 1.0 if (headroom["up_bar"] > headroom["down_bar"] and rng.random() < 0.6) else -1.0
                mag = float(rng.uniform(16.0, max(18.0, min(32.0, 0.34 * m_ss))))
                dm = sign * mag
            tgt1 = _safe_target(dm)
            if abs(tgt1 - m_ss) < 6.0:
                tgt1 = _safe_target(-dm)

            single_ramp = bool(event_params.get("single_ramp", False))
            if single_ramp:
                out_lag_h = float(event_params.get("outlet_lag_h", 0.0))
                m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss, [(t1_h, ramp_h, tgt1)], corner_frac=corner_frac
                )
                m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [(t1_h + out_lag_h, ramp_h, tgt1)],
                    corner_frac=corner_frac,
                )
            else:
                hold_h = float(event_params.get("hold_duration_h", rng.uniform(28.0, 64.0)))
                ramp2_h = float(event_params.get("return_ramp_h", rng.uniform(ramp_min, min(ramp_max, 18.0))))
                t2_h = min(t1_h + ramp_h + hold_h, total_duration_h - ramp2_h - 6.0)
                out_lag_h = float(event_params.get("outlet_lag_h", rng.uniform(2.5, 5.5)))
                tgt2 = _safe_target(-0.35 * (tgt1 - m_ss))
                m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h, ramp_h, tgt1),
                        (t2_h, ramp2_h, tgt2),
                    ],
                    corner_frac=corner_frac,
                )
                m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h + out_lag_h, ramp_h, tgt1),
                        (min(t2_h + out_lag_h, total_duration_h - ramp2_h - 1.0), ramp2_h, tgt2),
                    ],
                    corner_frac=corner_frac,
                )
            meta.update({"t1_h": t1_h, "ramp_h": ramp_h, "target_kg_s": tgt1})

        case "packing_unpacking":
            t_start = float(event_params.get("event_start_h", rng.uniform(ev_anchor_h + 0.5, ev_anchor_h + 3.5)))
            ramp_h = float(event_params.get("ramp_duration_h", rng.uniform(2.0, 6.0)))
            phase_dur_h = float(event_params.get("phase_duration_h", rng.uniform(18.0, 32.0)))
            n_cycles = int(event_params.get("n_cycles", 1))
            first_sign = 1.0 if (headroom["up_bar"] >= headroom["down_bar"]) else -1.0

            max_pack_rate = headroom["max_pack_kg"] / max((phase_dur_h + ramp_h) * SECONDS_PER_HOUR, 3600.0)
            max_draft_rate = headroom["max_draft_kg"] / max((phase_dur_h + ramp_h) * SECONDS_PER_HOUR, 3600.0)
            net_amp = float(
                event_params.get(
                    "net_flow_amp_kg_s",
                    rng.uniform(16.0, max(18.0, min(36.0, 0.85 * min(max_pack_rate, max_draft_rate)))),
                )
            )
            half_amp = 0.5 * net_amp
            in_wps: List[Tuple[float, float, float]] = []
            out_wps: List[Tuple[float, float, float]] = []
            t_cur = t_start
            for _ in range(n_cycles):
                if t_cur + 2.0 * (ramp_h + phase_dur_h) + 6.0 > total_duration_h:
                    break
                in_wps.append((t_cur, ramp_h, _safe_target(first_sign * half_amp)))
                out_wps.append((t_cur, ramp_h, _safe_target(-first_sign * half_amp)))
                t_cur += ramp_h + phase_dur_h
                in_wps.append((t_cur, ramp_h, _safe_target(-first_sign * half_amp)))
                out_wps.append((t_cur, ramp_h, _safe_target(first_sign * half_amp)))
                t_cur += ramp_h + phase_dur_h
            if t_cur + ramp_h < total_duration_h - 1.0:
                in_wps.append((t_cur, ramp_h, m_ss))
                out_wps.append((t_cur, ramp_h, m_ss))

            m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, in_wps, corner_frac=corner_frac
            )
            m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, out_wps, corner_frac=corner_frac
            )
            meta.update(
                {"t_start_h": t_start, "ramp_h": ramp_h, "net_amp_kg_s": net_amp, "n_cycles": n_cycles}
            )

        case "maintenance_intervention":
            t_start = float(event_params.get("event_start_h", rng.uniform(ev_anchor_h + 0.5, ev_anchor_h + 3.5)))
            ramp_down_h = float(event_params.get("ramp_duration_h", rng.uniform(1.5, 5.0)))
            ramp_up_h = float(event_params.get("recovery_ramp_h", rng.uniform(2.0, 9.0)))
            hold_h = float(event_params.get("hold_duration_h", rng.uniform(10.0, 24.0)))

            cut_frac = float(event_params.get("cutback_fraction", rng.uniform(0.24, 0.44)))
            cut_mag = float(event_params.get("delta_m_kg_s", max(16.0, cut_frac * m_ss)))
            in_maint = _safe_target(-abs(cut_mag))
            if abs(m_ss - in_maint) < 8.0:
                in_maint = max(15.0, m_ss - 12.0)

            draft_if_unmitigated_kg = abs(m_ss - in_maint) * (hold_h + 0.5 * (ramp_down_h + ramp_up_h)) * SECONDS_PER_HOUR
            if draft_if_unmitigated_kg > headroom["max_draft_kg"]:
                needed_follow = 1.0 - (headroom["max_draft_kg"] / max(draft_if_unmitigated_kg, 1.0))
                out_follow = float(np.clip(needed_follow + 0.10, 0.25, 0.72))
            else:
                out_follow = float(event_params.get("outlet_follow_frac", rng.uniform(0.18, 0.42)))
            out_maint = _safe_target(-abs(m_ss - in_maint) * out_follow)

            t_rec = min(t_start + ramp_down_h + hold_h, total_duration_h - ramp_up_h - 12.0)
            in_wps = [
                (t_start, ramp_down_h, in_maint),
                (t_rec, ramp_up_h, m_ss),
            ]
            out_wps = [
                (t_start, ramp_down_h, out_maint),
                (t_rec, ramp_up_h, m_ss),
            ]
            m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, in_wps, corner_frac=corner_frac
            )
            m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, out_wps, corner_frac=corner_frac
            )
            meta.update(
                {
                    "t_start_h": t_start,
                    "t_recovery_h": t_rec,
                    "in_maint_kg_s": in_maint,
                    "out_maint_kg_s": out_maint,
                    "ramp_down_h": ramp_down_h,
                    "ramp_up_h": ramp_up_h,
                }
            )

        case "compressor_trip_recovery":
            t_trip = float(event_params.get("event_start_h", rng.uniform(ev_anchor_h + 0.5, ev_anchor_h + 3.5)))
            crash_h = float(event_params.get("crash_ramp_h", rng.uniform(0.65, 1.50)))
            hold_down_h = float(event_params.get("hold_down_h", rng.uniform(8.0, 18.0)))
            rec_ramp_h = float(event_params.get("recovery_ramp_h", rng.uniform(3.0, 10.0)))

            trip_frac = float(event_params.get("trip_drop_fraction", rng.uniform(0.32, 0.52)))
            trip_drop = max(18.0, trip_frac * m_ss)
            in_trip = _safe_target(-trip_drop, lo=15.0)

            draft_raw_kg = (m_ss - in_trip) * (hold_down_h + 0.5 * rec_ramp_h) * SECONDS_PER_HOUR
            out_follow = float(
                np.clip(
                    1.0 - (0.85 * headroom["max_draft_kg"]) / max(draft_raw_kg, 1.0),
                    0.30,
                    0.78,
                )
            )
            out_curtail = _safe_target(-(m_ss - in_trip) * out_follow, lo=20.0)

            t_rec = min(t_trip + crash_h + hold_down_h, total_duration_h - rec_ramp_h - 36.0)
            repack_boost = min(0.30 * (m_ss - in_trip), max(0.0, headroom["m_upper"] - m_ss), 15.0)
            t_repack_end = min(t_rec + rec_ramp_h + float(rng.uniform(16.0, 32.0)), total_duration_h - 12.0)

            in_wps = [
                (t_trip, crash_h, in_trip),
                (t_rec, rec_ramp_h, _safe_target(repack_boost)),
                (t_repack_end, 4.0, m_ss),
            ]
            out_wps = [
                (t_trip + 1.0, max(crash_h * 1.5, 1.5), out_curtail),
                (t_rec, rec_ramp_h, m_ss),
            ]
            m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, in_wps, corner_frac=corner_frac
            )
            m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, out_wps, corner_frac=corner_frac
            )
            meta.update(
                {
                    "t_trip_h": t_trip,
                    "crash_h": crash_h,
                    "in_trip_kg_s": in_trip,
                    "t_recovery_h": t_rec,
                }
            )

        case "diurnal_demand_swing":
            amp_out_max = min(28.0, 0.30 * m_ss, max(16.0, m_ss - headroom["m_lower"]))
            amp_out = float(event_params.get("outlet_amp_kg_s", rng.uniform(16.0, max(18.0, amp_out_max))))
            atten = float(event_params.get("inlet_attenuation", rng.uniform(0.25, 0.50)))
            amp_in = amp_out * atten
            phase_out = float(event_params.get("phase_rad", rng.uniform(0.0, 2.0 * math.pi)))
            lag_h = float(event_params.get("inlet_lag_h", rng.uniform(4.0, 8.0)))
            phase_in = phase_out - (2.0 * math.pi * lag_h / 24.0)
            amp_72 = float(rng.uniform(4.0, min(9.0, 0.09 * m_ss)))
            phase_72 = float(rng.uniform(0.0, 2.0 * math.pi))

            onset_s = ev_anchor_h * SECONDS_PER_HOUR
            m_out_main = DiurnalFlowCallable(
                base_value=m_ss,
                amp_24h=amp_out,
                amp_12h=0.0,
                amp_72h=amp_72,
                phase_24h_rad=phase_out,
                phase_12h_rad=0.0,
                phase_72h_rad=phase_72,
                onset_start_s=onset_s,
                onset_duration_s=1.5 * SECONDS_PER_HOUR,
            )
            m_in_main = DiurnalFlowCallable(
                base_value=m_ss,
                amp_24h=amp_in,
                amp_12h=0.0,
                amp_72h=0.80 * amp_72,
                phase_24h_rad=phase_in,
                phase_12h_rad=0.0,
                phase_72h_rad=phase_72 - 0.30,
                onset_start_s=onset_s,
                onset_duration_s=1.5 * SECONDS_PER_HOUR,
            )
            meta.update({"amp_out_kg_s": amp_out, "amp_in_kg_s": amp_in, "lag_h": lag_h})

        case "ood_amplitude":
            # Extrapolative boundary stress (SPEC §5.2.1): low-suction [38, 44] bar or
            # high-throughput up to 145 kg/s while respecting [10, 100] bar validity.
            stress_mode = str(event_params.get("stress_mode", "auto"))
            if stress_mode == "auto":
                stress_mode = "low_suction" if p_anchor_bar < 60.0 else "high_throughput"
            t1_h = float(event_params.get("event_start_h", ev_anchor_h + rng.uniform(1.0, 8.0)))
            ramp_h = float(event_params.get("ramp_duration_h", rng.uniform(0.5, 3.0)))

            if stress_mode == "low_suction":
                # Deliberate draft dipping outlet pressure toward 38-44 bar, then recover
                target_drop_bar = max(2.0, min(headroom["p_out_est_bar"] - 39.0, 12.0))
                hold_h = float(event_params.get("hold_duration_h", rng.uniform(14.0, 28.0)))
                net_draft_rate = float(
                    np.clip(
                        (target_drop_bar * 4.2e5 * k_c) / max(hold_h * SECONDS_PER_HOUR, 3600.0),
                        10.0,
                        28.0,
                    )
                )
                in_low = max(20.0, m_ss - 0.65 * net_draft_rate)
                out_hi = min(145.0, m_ss + 0.35 * net_draft_rate)
                t2_h = min(t1_h + ramp_h + hold_h, total_duration_h - 60.0)
                t3_h = min(t2_h + hold_h + 6.0, total_duration_h - 12.0)
                m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h, ramp_h, in_low),
                        (t2_h, 3.0, min(145.0, m_ss + 0.45 * net_draft_rate)),
                        (t3_h, 4.0, m_ss),
                    ],
                    corner_frac=corner_frac,
                )
                m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h, ramp_h, out_hi),
                        (t2_h, 3.0, max(25.0, m_ss - 0.25 * net_draft_rate)),
                        (t3_h, 4.0, m_ss),
                    ],
                    corner_frac=corner_frac,
                )
            else:
                # High-throughput surge up to 145 kg/s with coupled packing pulse
                m_hi = float(event_params.get("peak_flow_kg_s", min(145.0, max(m_ss + 15.0, 136.0))))
                m_hi = float(min(m_hi, max(m_ss + 10.0, headroom["m_upper"] + 4.0), 145.0))
                hold_h = float(event_params.get("hold_duration_h", rng.uniform(20.0, 44.0)))
                t2_h = min(t1_h + ramp_h + hold_h, total_duration_h - 48.0)
                t3_h = min(t2_h + 24.0, total_duration_h - 10.0)
                m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h, ramp_h, m_hi),
                        (t2_h, 2.0, max(35.0, m_ss - 14.0)),
                        (t3_h, 4.0, m_ss),
                    ],
                    corner_frac=corner_frac,
                )
                m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                    m_ss,
                    [
                        (t1_h + 2.0, ramp_h, min(145.0, m_hi - 4.0)),
                        (t2_h + 2.0, 2.0, max(35.0, m_ss - 10.0)),
                        (t3_h + 2.0, 4.0, m_ss),
                    ],
                    corner_frac=corner_frac,
                )
            meta.update({"stress_mode": stress_mode})

        case "ood_corner_mhe":
            # Extreme Omega-vertex calibration stress (SPEC §5.2.2):
            # Strict 48h steady prefix + sharp multi-step excitation for L-BFGS MHE
            ramp_h = float(event_params.get("ramp_duration_h", rng.uniform(MIN_RAMP_H, 0.75)))
            step_amp = float(
                event_params.get(
                    "step_amp_kg_s",
                    min(26.0, 0.25 * m_ss, max(12.0, 0.65 * min(headroom["down_bar"], headroom["up_bar"]) * 1.5)),
                )
            )
            # Alternating pack -> throughput up -> draft -> throughput down -> return
            in_wps = [
                (ev_anchor_h + 1.0, ramp_h, _safe_target(+step_amp)),
                (ev_anchor_h + 25.0, ramp_h, _safe_target(-step_amp)),
                (ev_anchor_h + 61.0, ramp_h, _safe_target(+0.85 * step_amp)),
                (ev_anchor_h + 109.0, ramp_h, _safe_target(-0.75 * step_amp)),
                (ev_anchor_h + 157.0, 1.5, m_ss),
            ]
            out_wps = [
                (ev_anchor_h + 7.0, ramp_h, _safe_target(-0.45 * step_amp)),
                (ev_anchor_h + 33.0, ramp_h, _safe_target(+0.50 * step_amp)),
                (ev_anchor_h + 73.0, ramp_h, _safe_target(-0.35 * step_amp)),
                (ev_anchor_h + 121.0, ramp_h, _safe_target(+0.30 * step_amp)),
                (ev_anchor_h + 163.0, 1.5, m_ss),
            ]
            m_in_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, in_wps, corner_frac=corner_frac
            )
            m_out_main = PiecewiseSCurveCallable.from_waypoints_hr(
                m_ss, out_wps, corner_frac=corner_frac
            )
            meta.update({"ramp_h": ramp_h, "step_amp_kg_s": step_amp})

        case "ood_functional":
            wf = _spec_get(scenario_spec, "custom_flow_waveform", None)
            if wf is None:
                wf = event_params.get("custom_flow_waveform", None)
            if wf is None:
                raise ValueError(
                    "event_type='ood_functional' requires `custom_flow_waveform` on ScenarioSpec."
                )
            m_in_main = CustomWaveformEndpointCallable(wf, "inlet")
            m_out_main = CustomWaveformEndpointCallable(wf, "outlet")
            meta.update({"waveform_kind": event_params.get("waveform_kind", type(wf).__name__)})

        case "custom_callable":
            custom_bc = _spec_get(scenario_spec, "custom_bc", None)
            if custom_bc is None:
                custom_bc = event_params.get("custom_bc", None)
            if isinstance(custom_bc, BoundaryConditions):
                extra_bps = list(event_params.get("breakpoints_s", ()))
                for fn in (
                    custom_bc.inlet_flow_func,
                    custom_bc.outlet_flow_func,
                    custom_bc.Tinlet_func,
                    custom_bc.Toutlet_func,
                ):
                    extra_bps.extend(getattr(fn, "breakpoints_s", ()))
                return ScenarioBoundaryBundle(
                    bc=custom_bc,
                    breakpoints_s=tuple(sorted(set(float(x) for x in extra_bps))),
                    event_type=event_type,
                    is_steady_prefix=is_steady_prefix,
                    steady_prefix_h=steady_prefix_h,
                    total_duration_h=total_duration_h,
                    thermal_mode=thermal_mode,
                    T_in_base_K=T_in_base_K,
                    T_out_base_K=T_out_base_K,
                    metadata=meta,
                )

            wf = _spec_get(scenario_spec, "custom_flow_waveform", None)
            if wf is not None:
                m_in_main = CustomWaveformEndpointCallable(wf, "inlet")
                m_out_main = CustomWaveformEndpointCallable(wf, "outlet")
            else:
                in_fn = event_params.get("inlet_flow_func")
                out_fn = event_params.get("outlet_flow_func")
                if not (callable(in_fn) and callable(out_fn)):
                    raise ValueError(
                        "event_type='custom_callable' requires `custom_bc`, `custom_flow_waveform`, "
                        "or both `event_params['inlet_flow_func']` and `event_params['outlet_flow_func']`."
                    )
                m_in_main = in_fn
                m_out_main = out_fn

        case "steady_control":
            m_in_main = ConstCallable(m_ss)
            m_out_main = ConstCallable(m_ss)

        case _:
            raise ValueError(
                f"Unrecognized event_type {event_type!r}. Expected one of {VALID_EVENT_TYPES}."
            )

    # Combine with dynamic pre-event history when `is_steady_prefix == False`
    # (never alter OOD custom waveforms or explicit steady_control)
    if (
        not is_steady_prefix
        and event_type in ACTIVE_EVENT_FAMILIES
        and steady_prefix_h > 4.0
    ):
        pre_in, pre_out = _build_dynamic_prehistory(
            m_ss=m_ss,
            history_pattern=history_pattern,
            prefix_end_h=steady_prefix_h,
            headroom=headroom,
            rng=rng,
        )
        m_in_final: Callable[[Any], Any] = SumOffsetFlowCallable(m_ss, pre_in, m_in_main)
        m_out_final: Callable[[Any], Any] = SumOffsetFlowCallable(m_ss, pre_out, m_out_main)
    else:
        m_in_final = m_in_main
        m_out_final = m_out_main

    bc = BoundaryConditions(
        inlet_flow_func=m_in_final,
        outlet_flow_func=m_out_final,
        Tinlet_func=T_in_fn,
        Toutlet_func=T_out_fn,
        Tinlet_synoptic_func=T_in_syn_fn,
        Toutlet_synoptic_func=T_out_syn_fn,
    )

    # Collect all exact piecewise breakpoints for GL-16 splitting
    bps_all: List[float] = list(thermal_bps)
    for fn in (m_in_final, m_out_final, T_in_fn, T_out_fn):
        bps_all.extend(getattr(fn, "breakpoints_s", ()))
    bps_all.extend(float(x) for x in event_params.get("breakpoints_s", ()))
    t_end_s = total_duration_h * SECONDS_PER_HOUR
    clean_bps = tuple(sorted(set(x for x in bps_all if 0.0 < x < t_end_s)))

    return ScenarioBoundaryBundle(
        bc=bc,
        breakpoints_s=clean_bps,
        event_type=event_type,
        is_steady_prefix=is_steady_prefix,
        steady_prefix_h=steady_prefix_h,
        total_duration_h=total_duration_h,
        thermal_mode=thermal_mode,
        T_in_base_K=T_in_base_K,
        T_out_base_K=T_out_base_K,
        metadata=meta,
    )

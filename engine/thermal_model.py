"""
Two-Scale Latent-Factor Thermal Boundary Model, Causal 3-State Kalman Forecaster,
and Buried-Pipeline Spatial Thermal Coupling Helpers for the PipeTwin-450 Digital Twin.

This self-contained module implements Section 2.2 (A, B, C) of the v4 Technical
Specification for the 450 km Algerian Sahara Inlet -> Outlet trunkline:

1. Two-Scale Latent-Factor Boundary Generator & Fitter (Section 2.2A):
   Decomposes station temperatures T_j(t) (j in {in, out}) into:
     - Mean baseline mu_j [K]
     - Deterministic 2-harmonic diurnal cycle S_j(h(t)) (24 h + 12 h periods)
     - Shared regional Saharan synoptic Ornstein-Uhlenbeck process W(t)
       (unit stationary variance, decorrelation timescale tau_syn ~ 30.3 h,
       station loadings lambda = [lambda_in, lambda_out])
     - Independent local station OU thermal-inertia processes u_j(t)
       (decorrelation timescales tau_loc ~ [3.50, 3.28] h, 1-hour innovation
       scales sigma_u ~ [1.209, 0.368] K)
     - Smooth C^2 quintic steady-prefix ramp-in envelope g(t) (g(t) = 0 for
       t <= steady_prefix_hr, ensuring dT/dt == 0 identically during hold)
     - Smooth C^2 asymmetric tanh corridor B_{[T_min, T_max]}(.) strictly
       confining T_j(t) inside (T_j_min, T_j_max) at every continuous time t.

2. Causal 3-State Kalman Temperature Forecaster (Section 2.2B):
   Linear-Gaussian Kalman filter over latent state x_k = [W_k, u_in_k, u_out_k]^T
   that strictly causally assimilates observed SCADA station temperatures up to
   forecast origin t_0 (never reading rows t > t_0), then rolls forward
   analytically over [t_0, t_0 + F] to produce mean forecasts, 90% prediction
   intervals, and C^2-smooth CubicSpline callables for open-loop simulation.

3. Spatial Thermal Coupling Helpers (Section 2.2C):
   Supports both ``"pchip_instant"`` (baseline instantaneous PCHIP profile) and
   ``"pchip_damped_buried"`` (full diurnal/local fluctuations at above-ground
   station endpoints smoothly blended into 24-hour low-pass / synoptic forcing
   across the deep-buried pipeline interior).

Unit Discipline
---------------
All internal calculations, dataclass fields (suffixed ``_K`` or ``_hr`` / ``_s``),
and simulation callables use strict SI units:
- Temperatures: Kelvin [K] (conversion: T_K = T_C + 273.15)
- Simulation callable argument ``t``: seconds [s]
- Timescales / horizons / schedules: hours [h] where suffixed ``_hr``
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Module-Level Constants & Pre-Fitted Trunkline Archive Calibration
# ---------------------------------------------------------------------------

CELSIUS_TO_KELVIN: float = 273.15
SECONDS_PER_HOUR: float = 3600.0
OMEGA_24H: float = 2.0 * np.pi / 24.0
OMEGA_12H: float = 4.0 * np.pi / 24.0

VALID_THERMAL_MODES: Tuple[str, str] = ("pchip_instant", "pchip_damped_buried")

# Calibrated 2-harmonic OLS vectors [cos(w1 h), sin(w1 h), cos(w2 h), sin(w2 h)]
# verified directly against the 371-hour SCADA archive (data/scada_transient_317h.csv).
DEFAULT_INLET_HARM: Tuple[float, float, float, float] = (
    -0.55850,
    -0.92696,
    0.57784,
    1.13245,
)
DEFAULT_OUTLET_HARM: Tuple[float, float, float, float] = (
    -0.77089,
    -0.89414,
    0.17457,
    0.38288,
)

# Micro-margin preventing float64 tanh saturation from touching corridor endpoints
_CORRIDOR_EPS: float = 1.0e-6


# ---------------------------------------------------------------------------
# Internal Smooth Callables & Math Primitives
# ---------------------------------------------------------------------------

def _eval_diurnal_harmonics(
    hour: Union[float, np.ndarray],
    harm: Sequence[float],
) -> Union[float, np.ndarray]:
    """Evaluate 2-harmonic diurnal cycle S(h) = c1*cos(w1 h) + s1*sin(w1 h) + c2*cos(w2 h) + s2*sin(w2 h)."""
    c1, s1, c2, s2 = harm
    return (
        c1 * np.cos(OMEGA_24H * hour)
        + s1 * np.sin(OMEGA_24H * hour)
        + c2 * np.cos(OMEGA_12H * hour)
        + s2 * np.sin(OMEGA_12H * hour)
    )


def _eval_diurnal_harmonics_deriv_sec(
    hour: Union[float, np.ndarray],
    harm: Sequence[float],
) -> Union[float, np.ndarray]:
    """Evaluate dS/dt in [K/s] where hour = start_hour + t_sec / 3600."""
    c1, s1, c2, s2 = harm
    dS_dh = (
        -OMEGA_24H * c1 * np.sin(OMEGA_24H * hour)
        + OMEGA_24H * s1 * np.cos(OMEGA_24H * hour)
        - OMEGA_12H * c2 * np.sin(OMEGA_12H * hour)
        + OMEGA_12H * s2 * np.cos(OMEGA_12H * hour)
    )
    return dS_dh / SECONDS_PER_HOUR


def _quintic_ramp_and_deriv_sec(
    t_sec: Union[float, np.ndarray],
    hold_sec: float,
    ramp_sec: float,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Evaluate C^2-smooth steady-prefix ramp envelope g(t) and its time derivative dg/dt [1/s].

    - If hold_sec <= 0.0: g(t) = 1.0, dg/dt = 0.0 everywhere.
    - If t <= hold_sec: g(t) = 0.0, dg/dt = 0.0 identically.
    - If hold_sec < t < hold_sec + ramp_sec:
        s = (t - hold_sec) / ramp_sec
        g(t) = 6 s^5 - 15 s^4 + 10 s^3   (C^2 smooth: g(0)=g'(0)=g''(0)=0, g(1)=1, g'(1)=g''(1)=0)
        dg/dt = 30 s^2 (1 - s)^2 / ramp_sec
    - If t >= hold_sec + ramp_sec: g(t) = 1.0, dg/dt = 0.0.
    """
    is_scalar = np.ndim(t_sec) == 0
    if hold_sec <= 0.0:
        if is_scalar:
            return 1.0, 0.0
        arr = np.asarray(t_sec, dtype=np.float64)
        return np.ones_like(arr), np.zeros_like(arr)

    r_sec = max(float(ramp_sec), 1.0)
    if is_scalar:
        t_val = float(t_sec)
        if t_val <= hold_sec:
            return 0.0, 0.0
        if t_val >= hold_sec + r_sec:
            return 1.0, 0.0
        s = (t_val - hold_sec) / r_sec
        g = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
        dg = 30.0 * (s * s) * ((1.0 - s) ** 2) / r_sec
        return float(g), float(dg)

    t_arr = np.asarray(t_sec, dtype=np.float64)
    g = np.ones_like(t_arr)
    dg = np.zeros_like(t_arr)
    pre = t_arr <= hold_sec
    mid = (t_arr > hold_sec) & (t_arr < hold_sec + r_sec)
    g[pre] = 0.0
    if np.any(mid):
        s = (t_arr[mid] - hold_sec) / r_sec
        g[mid] = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
        dg[mid] = 30.0 * (s * s) * ((1.0 - s) ** 2) / r_sec
    return g, dg


def _asymmetric_tanh_bound_and_deriv(
    z: Union[float, np.ndarray],
    d_lo: float,
    d_hi: float,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Smooth C^2 asymmetric tanh corridor B(z) strictly inside (-d_lo, +d_hi).

    Because tanh(0) = 0, tanh'(0) = 1, tanh''(0) = 0, gluing:
      B(z) = d_hi_eff * tanh(z / d_hi_eff)   for z >= 0
      B(z) = d_lo_eff * tanh(z / d_lo_eff)   for z <  0
    is C^2-continuous across z = 0 with unit slope near 0, and using
    d_eff = d * (1 - 1e-6) guarantees strict open-interval containment even
    when |z / d| saturates IEEE-754 float64 tanh to +/-1.0.
    """
    d_hi_eff = d_hi * (1.0 - _CORRIDOR_EPS)
    d_lo_eff = d_lo * (1.0 - _CORRIDOR_EPS)
    if np.ndim(z) == 0:
        zf = float(z)
        if zf >= 0.0:
            th = float(np.tanh(zf / d_hi_eff))
            return d_hi_eff * th, 1.0 - th * th
        th = float(np.tanh(zf / d_lo_eff))
        return d_lo_eff * th, 1.0 - th * th

    z_arr = np.asarray(z, dtype=np.float64)
    d_eff = np.where(z_arr >= 0.0, d_hi_eff, d_lo_eff)
    th = np.tanh(z_arr / d_eff)
    return d_eff * th, 1.0 - th * th


class ClampedSplineCallable:
    """
    C^2-smooth CubicSpline wrapper with safe endpoint clamping for ODE solvers.

    Accepts scalar float or numpy ndarray ``t`` in seconds [s] and returns a
    Python ``float`` for scalar input or ``np.ndarray`` for array input.
    """

    def __init__(
        self,
        t_sec: np.ndarray,
        values: np.ndarray,
        *,
        bc_type: str = "not-a-knot",
    ) -> None:
        t_arr = np.asarray(t_sec, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.size != v_arr.size:
            raise ValueError("t_sec and values must be 1-D arrays of equal length.")
        if t_arr.size == 0:
            raise ValueError("Cannot construct spline from empty arrays.")

        # Ensure strictly increasing knots if duplicate timestamps exist
        if t_arr.size > 1:
            order = np.argsort(t_arr, kind="mergesort")
            t_arr = t_arr[order]
            v_arr = v_arr[order]
            keep = np.concatenate([[True], np.diff(t_arr) > 0.0])
            t_arr = t_arr[keep]
            v_arr = v_arr[keep]

        self.t_min: float = float(t_arr[0])
        self.t_max: float = float(t_arr[-1])
        self._is_constant: bool = bool(
            t_arr.size < 2 or np.max(np.abs(v_arr - v_arr[0])) <= 1.0e-15
        )
        self._const_val: float = float(v_arr[0])
        if self._is_constant:
            self.spline: Optional[CubicSpline] = None
            self._deriv_spline: Optional[CubicSpline] = None
        else:
            effective_bc = bc_type if t_arr.size >= 3 else "natural"
            self.spline = CubicSpline(t_arr, v_arr, bc_type=effective_bc, extrapolate=False)
            self._deriv_spline = self.spline.derivative(1)

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        is_scalar = np.ndim(t) == 0
        if self._is_constant:
            if is_scalar:
                return self._const_val
            return np.full(np.shape(t), self._const_val, dtype=np.float64)

        if is_scalar:
            tc = float(t)
            if tc <= self.t_min:
                tc = self.t_min
            elif tc >= self.t_max:
                tc = self.t_max
            return float(self.spline(tc))

        t_arr = np.clip(np.asarray(t, dtype=np.float64), self.t_min, self.t_max)
        return np.asarray(self.spline(t_arr), dtype=np.float64)

    def derivative(self, nu: int = 1) -> Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]:
        """Return callable evaluating the ``nu``-th time derivative [K / s^nu]."""
        if nu < 1:
            return self
        if self._is_constant or self.spline is None:
            def _zero(t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
                if np.ndim(t) == 0:
                    return 0.0
                return np.zeros(np.shape(t), dtype=np.float64)
            return _zero

        d_spl = self._deriv_spline if nu == 1 else self.spline.derivative(nu)
        t_min, t_max = self.t_min, self.t_max

        def _deriv(t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
            if np.ndim(t) == 0:
                tf = float(t)
                if tf < t_min or tf > t_max:
                    return 0.0
                return float(d_spl(tf))
            t_arr = np.asarray(t, dtype=np.float64)
            out = np.zeros_like(t_arr, dtype=np.float64)
            inside = (t_arr >= t_min) & (t_arr <= t_max)
            if np.any(inside):
                out[inside] = d_spl(t_arr[inside])
            return out

        return _deriv


class BoundedThermalCallable:
    """
    C^2-smooth, strictly corridor-bounded temperature callable built on a CubicSpline
    of the latent stochastic process.

    Evaluates:
        T(t) = mu_base + g(t) * B_{[T_min, T_max]}( S(h(t)) + stochastic_scale * eta_spline(t) )

    Properties guaranteed everywhere on R:
      - Strictly inside (T_min, T_max) for every continuous t (zero spline overshoot)
      - C^2-continuous across all knots, across z = 0, and across the steady-prefix ramp
      - Identically constant (dT/dt == 0.0) for all t <= steady_prefix_sec
    """

    def __init__(
        self,
        *,
        mu_base_K: float,
        T_min_K: float,
        T_max_K: float,
        harm: Optional[Tuple[float, float, float, float]],
        start_hour: float,
        hold_sec: float,
        ramp_sec: float,
        stochastic_scale: float,
        eta_spline: ClampedSplineCallable,
    ) -> None:
        if not (T_min_K < mu_base_K < T_max_K):
            raise ValueError(
                f"Baseline mean mu_base_K={mu_base_K:.3f} must lie strictly inside "
                f"({T_min_K:.3f}, {T_max_K:.3f})."
            )
        self.mu_base_K = float(mu_base_K)
        self.T_min_K = float(T_min_K)
        self.T_max_K = float(T_max_K)
        self._d_lo = self.mu_base_K - self.T_min_K
        self._d_hi = self.T_max_K - self.mu_base_K
        self.harm = tuple(float(x) for x in harm) if harm is not None else None
        self.start_hour = float(start_hour)
        self.hold_sec = max(float(hold_sec), 0.0)
        self.ramp_sec = max(float(ramp_sec), 1.0)
        self.stochastic_scale = float(stochastic_scale)
        self._eta = eta_spline
        self._eta_deriv = eta_spline.derivative(1)
        self.spline = eta_spline.spline
        self.t_min = eta_spline.t_min
        self.t_max = eta_spline.t_max

    def __call__(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        is_scalar = np.ndim(t) == 0
        if is_scalar:
            tf = float(t)
            if self.hold_sec > 0.0 and tf <= self.hold_sec:
                return self.mu_base_K
            tc = min(max(tf, self.t_min), self.t_max)
            g, _ = _quintic_ramp_and_deriv_sec(tc, self.hold_sec, self.ramp_sec)
            if g == 0.0:
                return self.mu_base_K
            z = 0.0
            if self.harm is not None:
                h = self.start_hour + tc / SECONDS_PER_HOUR
                z += float(_eval_diurnal_harmonics(h, self.harm))
            if self.stochastic_scale != 0.0:
                z += self.stochastic_scale * float(self._eta(tc))
            bz, _ = _asymmetric_tanh_bound_and_deriv(z, self._d_lo, self._d_hi)
            return float(self.mu_base_K + g * bz)

        t_arr = np.asarray(t, dtype=np.float64)
        tc = np.clip(t_arr, self.t_min, self.t_max)
        g, _ = _quintic_ramp_and_deriv_sec(tc, self.hold_sec, self.ramp_sec)
        z = np.zeros_like(tc, dtype=np.float64)
        if self.harm is not None:
            h = self.start_hour + tc / SECONDS_PER_HOUR
            z = z + _eval_diurnal_harmonics(h, self.harm)
        if self.stochastic_scale != 0.0:
            z = z + self.stochastic_scale * np.asarray(self._eta(tc), dtype=np.float64)
        bz, _ = _asymmetric_tanh_bound_and_deriv(z, self._d_lo, self._d_hi)
        return self.mu_base_K + g * bz

    def derivative(self, nu: int = 1) -> Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]:
        """Return callable for exact analytical first derivative dT/dt [K/s] (or finite diff for nu > 1)."""
        if nu < 1:
            return self
        if nu > 1:
            d1 = self.derivative(1)
            eps = 1.0e-2
            def _higher(t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
                return (d1(t + eps) - d1(t - eps)) / (2.0 * eps)
            return _higher

        def _dT_dt(t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
            is_scalar = np.ndim(t) == 0
            if is_scalar:
                tf = float(t)
                if (self.hold_sec > 0.0 and tf <= self.hold_sec) or tf < self.t_min or tf > self.t_max:
                    return 0.0
                g, dg = _quintic_ramp_and_deriv_sec(tf, self.hold_sec, self.ramp_sec)
                if g == 0.0 and dg == 0.0:
                    return 0.0
                z = 0.0
                dz = 0.0
                if self.harm is not None:
                    h = self.start_hour + tf / SECONDS_PER_HOUR
                    z += float(_eval_diurnal_harmonics(h, self.harm))
                    dz += float(_eval_diurnal_harmonics_deriv_sec(h, self.harm))
                if self.stochastic_scale != 0.0:
                    z += self.stochastic_scale * float(self._eta(tf))
                    dz += self.stochastic_scale * float(self._eta_deriv(tf))
                bz, dbz = _asymmetric_tanh_bound_and_deriv(z, self._d_lo, self._d_hi)
                return float(dg * bz + g * dbz * dz)

            t_arr = np.asarray(t, dtype=np.float64)
            out = np.zeros_like(t_arr, dtype=np.float64)
            active = (t_arr >= self.t_min) & (t_arr <= self.t_max)
            if self.hold_sec > 0.0:
                active = active & (t_arr > self.hold_sec)
            if not np.any(active):
                return out
            ta = t_arr[active]
            g, dg = _quintic_ramp_and_deriv_sec(ta, self.hold_sec, self.ramp_sec)
            z = np.zeros_like(ta, dtype=np.float64)
            dz = np.zeros_like(ta, dtype=np.float64)
            if self.harm is not None:
                h = self.start_hour + ta / SECONDS_PER_HOUR
                z = z + _eval_diurnal_harmonics(h, self.harm)
                dz = dz + _eval_diurnal_harmonics_deriv_sec(h, self.harm)
            if self.stochastic_scale != 0.0:
                z = z + self.stochastic_scale * np.asarray(self._eta(ta), dtype=np.float64)
                dz = dz + self.stochastic_scale * np.asarray(self._eta_deriv(ta), dtype=np.float64)
            bz, dbz = _asymmetric_tanh_bound_and_deriv(z, self._d_lo, self._d_hi)
            out[active] = dg * bz + g * dbz * dz
            return out

        return _dT_dt


# ---------------------------------------------------------------------------
# SCADA Thermal DataFrame Parsing Helper
# ---------------------------------------------------------------------------

def load_scada_thermal_dataframe(
    source: Union[str, Path, pd.DataFrame],
    *,
    temp_unit: str = "auto",
    start_hour: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Parse a SCADA CSV path or DataFrame into clean SI arrays for thermal modeling.

    Handles column whitespace (including ``data/scada_transient_317h.csv``),
    Celsius-to-Kelvin auto-detection (median < 150 -> °C), numeric elapsed-hour
    columns (``TIME_H`` / ``T_HOURS``), and calendar timestamp parsing.

    Returns
    -------
    dict
        Keys: ``t_hours``, ``t_sec``, ``clock_hours``, ``start_hour``, ``dt_hr``,
        ``T_in_K``, ``T_out_K``, ``T_in_C``, ``T_out_C``, ``n_rows``, ``dates``.
    """
    if isinstance(source, (str, Path)):
        df = pd.read_csv(source)
    elif isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        raise TypeError(f"Expected CSV path or pandas DataFrame, got {type(source)!r}")

    if len(df) == 0:
        raise ValueError("Input SCADA DataFrame is empty.")

    col_map = {c.strip().upper(): c for c in df.columns}

    def _find_col(candidates: Sequence[str], label: str) -> str:
        for cand in candidates:
            if cand.upper() in col_map:
                return col_map[cand.upper()]
        raise KeyError(
            f"Could not find {label} column among {list(df.columns)}. "
            f"Expected one of {list(candidates)}."
        )

    in_col = _find_col(
        ("INLET T", "INLET_T", "T_IN_K", "T_IN", "T_IN_C", "INLET_TEMP_K", "INLET_TEMP_C"),
        "inlet temperature",
    )
    out_col = _find_col(
        ("OUTLET T", "OUTLET_T", "T_OUT_K", "T_OUT", "T_OUT_C", "OUTLET_TEMP_K", "OUTLET_TEMP_C"),
        "outlet temperature",
    )

    raw_in = pd.to_numeric(df[in_col], errors="coerce").to_numpy(dtype=np.float64)
    raw_out = pd.to_numeric(df[out_col], errors="coerce").to_numpy(dtype=np.float64)
    if not (np.all(np.isfinite(raw_in)) and np.all(np.isfinite(raw_out))):
        raise ValueError("Temperature columns contain NaN or non-finite values.")

    unit = str(temp_unit).strip().lower()
    if unit == "auto":
        if in_col.strip().upper().endswith("_K") and np.median(raw_in) > 150.0:
            is_kelvin = True
        elif in_col.strip().upper().endswith("_C") and np.median(raw_in) < 150.0:
            is_kelvin = False
        else:
            is_kelvin = bool(np.median(raw_in) > 150.0 and np.median(raw_out) > 150.0)
    elif unit in ("k", "kelvin"):
        is_kelvin = True
    elif unit in ("c", "degc", "celsius"):
        is_kelvin = False
    else:
        raise ValueError(f"Unsupported temp_unit={temp_unit!r}; use 'auto', 'C', or 'K'.")

    T_in_K = raw_in.copy() if is_kelvin else raw_in + CELSIUS_TO_KELVIN
    T_out_K = raw_out.copy() if is_kelvin else raw_out + CELSIUS_TO_KELVIN

    dates = None
    hour_col = None
    for cand in ("TIME_H", "T_HOURS", "ELAPSED_H", "HOURS"):
        if cand in col_map:
            hour_col = col_map[cand]
            break

    date_col = None
    if hour_col is None:
        for cand in ("DATE", "DATETIME", "TIMESTAMP", "TIME"):
            if cand in col_map:
                date_col = col_map[cand]
                break

    if hour_col is not None:
        t_hours = pd.to_numeric(df[hour_col], errors="raise").to_numpy(dtype=np.float64)
        t_hours = t_hours - t_hours[0]
        s_hr = 0.0 if start_hour is None else float(start_hour)
        clock_hours = (s_hr + t_hours) % 24.0
    elif date_col is not None:
        if pd.api.types.is_numeric_dtype(df[date_col]):
            t_hours = pd.to_numeric(df[date_col], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isnan(t_hours)):
                t_hours = np.arange(len(df), dtype=np.float64)
            else:
                t_hours = t_hours - t_hours[0]
            s_hr = 0.0 if start_hour is None else float(start_hour)
            clock_hours = (s_hr + t_hours) % 24.0
        else:
            parsed_dt = pd.to_datetime(df[date_col], errors="coerce")
            if not parsed_dt.isna().any():
                dates = parsed_dt
                t_hours = ((parsed_dt - parsed_dt.iloc[0]).dt.total_seconds() / SECONDS_PER_HOUR).to_numpy(dtype=np.float64)
                inferred_start = float(parsed_dt.iloc[0].hour + parsed_dt.iloc[0].minute / 60.0 + parsed_dt.iloc[0].second / 3600.0)
                s_hr = inferred_start if start_hour is None else float(start_hour)
                clock_hours = (s_hr + t_hours) % 24.0
            else:
                t_hours = pd.to_numeric(df[date_col], errors="coerce").to_numpy(dtype=np.float64)
                if np.any(np.isnan(t_hours)):
                    t_hours = np.arange(len(df), dtype=np.float64)
                else:
                    t_hours = t_hours - t_hours[0]
                s_hr = 0.0 if start_hour is None else float(start_hour)
                clock_hours = (s_hr + t_hours) % 24.0
    elif "T_SEC" in col_map:
        t_hours = pd.to_numeric(df[col_map["T_SEC"]], errors="raise").to_numpy(dtype=np.float64) / SECONDS_PER_HOUR
        s_hr = 0.0 if start_hour is None else float(start_hour)
        clock_hours = (s_hr + t_hours) % 24.0
    else:
        t_hours = np.arange(len(df), dtype=np.float64)
        s_hr = 0.0 if start_hour is None else float(start_hour)
        clock_hours = (s_hr + t_hours) % 24.0

    dt_hr = float(np.median(np.diff(t_hours))) if t_hours.size > 1 else 1.0
    if dt_hr <= 0.0 or not np.isfinite(dt_hr):
        dt_hr = 1.0

    return {
        "n_rows": int(len(df)),
        "dates": dates,
        "t_hours": t_hours,
        "t_sec": t_hours * SECONDS_PER_HOUR,
        "clock_hours": clock_hours,
        "start_hour": float(s_hr),
        "dt_hr": dt_hr,
        "T_in_K": T_in_K,
        "T_out_K": T_out_K,
        "T_in_C": T_in_K - CELSIUS_TO_KELVIN,
        "T_out_C": T_out_K - CELSIUS_TO_KELVIN,
    }


# ---------------------------------------------------------------------------
# Section 2.2A: Two-Scale Latent-Factor Thermal Model & Fitter
# ---------------------------------------------------------------------------

@dataclass
class TwoScaleThermalParams:
    """
    Calibrated parameters of the Benth-type Two-Scale Latent-Factor thermal model.

    Defaults are the pre-fitted trunkline archive parameters verified against the
    371-hour field record (``data/scada_transient_317h.csv``):
      - mu_in_K = 319.16905 K (46.02 °C), mu_out_K = 291.03666 K (17.89 °C)
      - 2-harmonic diurnal vectors inlet_harm, outlet_harm [c1, s1, c2, s2] [K]
      - Shared synoptic OU timescale tau_syn_hr = 30.3 h, loadings lambda = [2.003, 0.805] K
      - Local station OU timescales tau_loc = [3.50, 3.28] h, 1-hour innovation
        standard deviations sigma_u = [1.209, 0.368] K (yielding stationary local
        stds sqrt(sigma_u^2 / (1 - exp(-2 / tau_loc))) = [1.832, 0.545] K and
        total residual stds [2.715, 0.972] K matching empirical [2.715, 0.972] K).
      - Measurement noise stds obs_noise = [0.05, 0.025] K and empirical-Bayes
        NIS calibration factor kalman_q_scale = 0.86 for 90% forecast intervals.
    """

    mu_in_K: float = 319.16905
    mu_out_K: float = 291.03666
    inlet_harm: Tuple[float, float, float, float] = DEFAULT_INLET_HARM
    outlet_harm: Tuple[float, float, float, float] = DEFAULT_OUTLET_HARM
    tau_syn_hr: float = 30.3
    lambda_in_K: float = 2.003
    lambda_out_K: float = 0.805
    tau_loc_in_hr: float = 3.50
    tau_loc_out_hr: float = 3.28
    sigma_u_in_K: float = 1.209
    sigma_u_out_K: float = 0.368
    obs_noise_in_K: float = 0.05
    obs_noise_out_K: float = 0.025
    kalman_q_scale: float = 0.86

    @property
    def u_in_stationary_var(self) -> float:
        """Exact stationary variance of local inlet OU process u_in [K^2]."""
        phi1 = np.exp(-1.0 / max(self.tau_loc_in_hr, 1.0e-6))
        return float(self.sigma_u_in_K ** 2 / max(1.0 - phi1 ** 2, 1.0e-9))

    @property
    def u_out_stationary_var(self) -> float:
        """Exact stationary variance of local outlet OU process u_out [K^2]."""
        phi2 = np.exp(-1.0 / max(self.tau_loc_out_hr, 1.0e-6))
        return float(self.sigma_u_out_K ** 2 / max(1.0 - phi2 ** 2, 1.0e-9))

    def diurnal_in(self, hour: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Deterministic 2-harmonic inlet diurnal anomaly S_in(h) [K]."""
        return _eval_diurnal_harmonics(hour, self.inlet_harm)

    def diurnal_out(self, hour: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Deterministic 2-harmonic outlet diurnal anomaly S_out(h) [K]."""
        return _eval_diurnal_harmonics(hour, self.outlet_harm)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize parameters to a JSON-friendly dictionary."""
        d = asdict(self)
        d["inlet_harm"] = list(self.inlet_harm)
        d["outlet_harm"] = list(self.outlet_harm)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TwoScaleThermalParams":
        """Reconstruct parameters from a dictionary (missing keys use archive defaults)."""
        defaults = cls().to_dict()
        merged = {**defaults, **dict(data)}
        merged["inlet_harm"] = tuple(float(x) for x in merged["inlet_harm"])
        merged["outlet_harm"] = tuple(float(x) for x in merged["outlet_harm"])
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in merged.items() if k in valid_keys})

    @classmethod
    def default_trunkline(cls) -> "TwoScaleThermalParams":
        """Return the calibrated trunkline 371-hour archive parameter set."""
        return cls()

    @classmethod
    def fit_from_csv(
        cls,
        csv_path: Union[str, Path],
        *,
        temp_unit: str = "auto",
        start_hour: Optional[float] = None,
        max_lag_hr: int = 24,
    ) -> "TwoScaleThermalParams":
        """Load a field SCADA CSV and fit all Two-Scale parameters."""
        return cls.fit_from_dataframe(
            pd.read_csv(csv_path),
            temp_unit=temp_unit,
            start_hour=start_hour,
            max_lag_hr=max_lag_hr,
        )

    @classmethod
    def fit_from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        dt_hr: Optional[float] = None,
        temp_unit: str = "auto",
        start_hour: Optional[float] = None,
        max_lag_hr: int = 24,
    ) -> "TwoScaleThermalParams":
        """
        Re-fit all Two-Scale parameters from a field SCADA DataFrame.

        Stage 1: Ordinary Least Squares (OLS) for baseline means ``mu_j`` and
                 2-harmonic diurnal vectors ``inlet_harm``, ``outlet_harm``.
        Stage 2: Fast weighted multi-lag autocovariance & cross-covariance matching
                 for synoptic timescale ``tau_syn_hr``, factor loadings ``lambda``,
                 local timescales ``tau_loc``, and 1-hour innovation scales ``sigma_u``.
        Stage 3: Empirical Normalized Innovation Squared (NIS) calibration of
                 ``kalman_q_scale`` for well-calibrated 90% forecast intervals.
        """
        parsed = load_scada_thermal_dataframe(df, temp_unit=temp_unit, start_hour=start_hour)
        t_h = parsed["t_hours"]
        h = parsed["clock_hours"]
        T_in = parsed["T_in_K"]
        T_out = parsed["T_out_K"]
        step_hr = float(parsed["dt_hr"] if dt_hr is None else dt_hr)
        if step_hr <= 0.0:
            step_hr = 1.0

        # Stage 1: OLS baseline + 2-harmonic diurnal cycle
        X = np.column_stack(
            [
                np.ones_like(h),
                np.cos(OMEGA_24H * h),
                np.sin(OMEGA_24H * h),
                np.cos(OMEGA_12H * h),
                np.sin(OMEGA_12H * h),
            ]
        )
        beta_in, *_ = np.linalg.lstsq(X, T_in, rcond=None)
        beta_out, *_ = np.linalg.lstsq(X, T_out, rcond=None)

        mu_in = float(beta_in[0])
        mu_out = float(beta_out[0])
        inlet_harm = tuple(float(v) for v in beta_in[1:5])
        outlet_harm = tuple(float(v) for v in beta_out[1:5])

        r1 = T_in - X @ beta_in
        r2 = T_out - X @ beta_out
        n = len(r1)

        if n < 12:
            # Very short record: preserve sensible prior timescales, scale amplitudes
            s1 = max(float(np.std(r1)), 0.1)
            s2 = max(float(np.std(r2)), 0.05)
            return cls(
                mu_in_K=mu_in,
                mu_out_K=mu_out,
                inlet_harm=inlet_harm,
                outlet_harm=outlet_harm,
                lambda_in_K=0.7 * s1,
                lambda_out_K=0.7 * s2,
                sigma_u_in_K=0.45 * s1,
                sigma_u_out_K=0.45 * s2,
            )

        # Stage 2: Exact variance-preserving weighted ACF + short-lag variogram matching
        max_lag_steps = min(max(4, int(round(max_lag_hr / step_hr))), max(4, n // 4))
        lags_hr = np.arange(max_lag_steps + 1, dtype=np.float64) * step_hr
        g11 = np.array(
            [np.mean(r1[: n - k] * r1[k:]) if k > 0 else np.mean(r1 * r1) for k in range(max_lag_steps + 1)],
            dtype=np.float64,
        )
        g22 = np.array(
            [np.mean(r2[: n - k] * r2[k:]) if k > 0 else np.mean(r2 * r2) for k in range(max_lag_steps + 1)],
            dtype=np.float64,
        )
        g12 = np.array(
            [
                0.5 * (np.mean(r1[: n - k] * r2[k:]) + np.mean(r2[: n - k] * r1[k:]))
                if k > 0
                else np.mean(r1 * r2)
                for k in range(max_lag_steps + 1)
            ],
            dtype=np.float64,
        )

        # Short-lag variogram (structure function) directly pins local tau_loc & sigma_u
        short_k = tuple(k for k in (1, 2, 3) if k < n)
        short_lags = np.array(short_k, dtype=np.float64) * step_hr
        v1_emp = np.array([np.mean((r1[k:] - r1[: n - k]) ** 2) for k in short_k], dtype=np.float64)
        v2_emp = np.array([np.mean((r2[k:] - r2[: n - k]) ** 2) for k in short_k], dtype=np.float64)

        var1 = max(float(g11[0]), 1.0e-6)
        var2 = max(float(g22[0]), 1.0e-6)
        s1 = float(np.sqrt(var1))
        s2 = float(np.sqrt(var2))
        sign_12 = 1.0 if g12[0] >= 0.0 else -1.0

        w_acf = 1.0 / np.sqrt(1.0 + lags_hr / 4.0)
        w_acf[0] = 3.0
        w_var = np.array([3.0, 2.0, 1.5][: len(short_k)], dtype=np.float64)

        def _acf_variogram_residuals(p: np.ndarray) -> np.ndarray:
            tau_s = np.exp(p[0])
            f1 = p[1]
            f2 = p[2]
            tau_u1 = np.exp(p[3])
            tau_u2 = np.exp(p[4])

            lam1 = np.sqrt(f1 * var1)
            lam2 = sign_12 * np.sqrt(f2 * var2)
            vu1 = (1.0 - f1) * var1
            vu2 = (1.0 - f2) * var2

            pw = np.exp(-lags_hr / tau_s)
            pu1 = np.exp(-lags_hr / tau_u1)
            pu2 = np.exp(-lags_hr / tau_u2)
            m11 = lam1 * lam1 * pw + vu1 * pu1
            m22 = lam2 * lam2 * pw + vu2 * pu2
            m12 = lam1 * lam2 * pw

            v1_mod = 2.0 * (
                lam1 * lam1 * (1.0 - np.exp(-short_lags / tau_s))
                + vu1 * (1.0 - np.exp(-short_lags / tau_u1))
            )
            v2_mod = 2.0 * (
                lam2 * lam2 * (1.0 - np.exp(-short_lags / tau_s))
                + vu2 * (1.0 - np.exp(-short_lags / tau_u2))
            )
            return np.concatenate(
                [
                    w_acf * (m11 - g11) / var1,
                    w_acf * (m22 - g22) / var2,
                    w_acf * (m12 - g12) / (s1 * s2),
                    w_var * (v1_mod - v1_emp) / max(float(v1_emp[0]), 1.0e-4),
                    w_var * (v2_mod - v2_emp) / max(float(v2_emp[0]), 1.0e-4),
                ]
            )

        p0 = np.array([np.log(30.0), 0.55, 0.65, np.log(3.5), np.log(3.3)], dtype=np.float64)
        lb = np.array([np.log(12.0), 0.05, 0.05, np.log(0.5), np.log(0.5)], dtype=np.float64)
        ub = np.array([np.log(120.0), 0.95, 0.95, np.log(8.0), np.log(8.0)], dtype=np.float64)
        opt = least_squares(_acf_variogram_residuals, p0, bounds=(lb, ub), max_nfev=300)
        p = opt.x

        tau_syn = float(np.exp(p[0]))
        f1 = float(p[1])
        f2 = float(p[2])
        tau_u1 = float(np.exp(p[3]))
        tau_u2 = float(np.exp(p[4]))
        lam1 = float(np.sqrt(f1 * var1))
        lam2 = float(sign_12 * np.sqrt(f2 * var2))
        vu1 = (1.0 - f1) * var1
        vu2 = (1.0 - f2) * var2

        # Convert stationary local OU variance back to 1-hour innovation standard deviation
        su1 = float(np.sqrt(max(vu1 * (1.0 - np.exp(-2.0 / tau_u1)), 1.0e-8)))
        su2 = float(np.sqrt(max(vu2 * (1.0 - np.exp(-2.0 / tau_u2)), 1.0e-8)))

        prelim = cls(
            mu_in_K=mu_in,
            mu_out_K=mu_out,
            inlet_harm=inlet_harm,
            outlet_harm=outlet_harm,
            tau_syn_hr=tau_syn,
            lambda_in_K=lam1,
            lambda_out_K=lam2,
            tau_loc_in_hr=tau_u1,
            tau_loc_out_hr=tau_u2,
            sigma_u_in_K=su1,
            sigma_u_out_K=su2,
            obs_noise_in_K=0.05,
            obs_noise_out_K=0.025,
            kalman_q_scale=1.0,
        )

        # Stage 3: Empirical multi-horizon conformal + NIS calibration of kalman_q_scale
        kf = KalmanThermalForecaster(prelim)
        filt = kf.filter(t_h, T_in, T_out, start_hour=parsed["start_hour"])
        H, R, _ = kf._obs_matrices()
        z90 = float(norm.ppf(0.95))
        z_abs: list[float] = []
        for hor_hr in (1.0, 6.0, 24.0):
            hor_steps = max(1, int(round(hor_hr / step_hr)))
            if hor_steps >= n:
                continue
            F_h, Q_h = kf._matrices_for_dt(hor_steps * step_hr)
            for k in range(n - hor_steps):
                x_h = F_h @ filt["x_filt"][k]
                P_h = F_h @ filt["P_filt"][k] @ F_h.T + Q_h
                y_h = H @ x_h
                S_y = H @ P_h @ H.T + R
                ch = parsed["start_hour"] + float(t_h[k + hor_steps])
                e_in = float(T_in[k + hor_steps]) - (mu_in + float(prelim.diurnal_in(ch)) + float(y_h[0]))
                e_out = float(T_out[k + hor_steps]) - (mu_out + float(prelim.diurnal_out(ch)) + float(y_h[1]))
                z_abs.append(abs(e_in) / float(np.sqrt(max(S_y[0, 0], 1.0e-12))))
                z_abs.append(abs(e_out) / float(np.sqrt(max(S_y[1, 1], 1.0e-12))))

        if len(z_abs) >= 20:
            emp_q90 = float(np.percentile(z_abs, 90.0))
            q_scale = float(np.clip((emp_q90 / z90) ** 2, 0.70, 1.10))
        else:
            nis_vals = filt["nis"][1:] if len(filt["nis"]) > 1 else filt["nis"]
            q_scale = float(np.clip(np.mean(nis_vals) / 2.0, 0.70, 1.10)) if nis_vals.size else 0.86

        prelim.kalman_q_scale = q_scale
        return prelim


@dataclass
class TwoScaleThermalConfig:
    """
    Configuration for synthesizing coupled inlet/outlet thermal boundary trajectories.

    All temperatures are stored in strict SI Kelvin [K]. Use ``from_celsius``
    when constructing from plant SCADA °C inputs.
    """

    t_end_hr: float = 371.0
    dt_hr: float = 1.0
    T_in_min_K: float = 308.15
    T_in_max_K: float = 330.15
    T_out_min_K: float = 285.15
    T_out_max_K: float = 298.15
    start_hour: float = 0.0
    steady_prefix_hr: float = 0.0
    ramp_duration_hr: float = 3.0
    stochastic_scale: float = 1.0
    seed: Optional[int] = None
    center_to_corridor: bool = False

    def __post_init__(self) -> None:
        if self.t_end_hr < 0.0:
            raise ValueError(f"t_end_hr must be non-negative, got {self.t_end_hr}")
        if self.dt_hr <= 0.0:
            raise ValueError(f"dt_hr must be positive, got {self.dt_hr}")
        if self.T_in_min_K >= self.T_in_max_K:
            raise ValueError(
                f"T_in_min_K ({self.T_in_min_K}) must be strictly less than T_in_max_K ({self.T_in_max_K})"
            )
        if self.T_out_min_K >= self.T_out_max_K:
            raise ValueError(
                f"T_out_min_K ({self.T_out_min_K}) must be strictly less than T_out_max_K ({self.T_out_max_K})"
            )
        if self.steady_prefix_hr < 0.0:
            raise ValueError(f"steady_prefix_hr must be non-negative, got {self.steady_prefix_hr}")
        if self.ramp_duration_hr <= 0.0:
            raise ValueError(f"ramp_duration_hr must be positive, got {self.ramp_duration_hr}")
        if self.stochastic_scale < 0.0:
            raise ValueError(f"stochastic_scale must be non-negative, got {self.stochastic_scale}")

    @classmethod
    def from_celsius(
        cls,
        *,
        t_end_hr: float = 371.0,
        dt_hr: float = 1.0,
        T_in_min_C: float = 35.0,
        T_in_max_C: float = 57.0,
        T_out_min_C: float = 12.0,
        T_out_max_C: float = 25.0,
        start_hour: float = 0.0,
        steady_prefix_hr: float = 0.0,
        ramp_duration_hr: float = 3.0,
        stochastic_scale: float = 1.0,
        seed: Optional[int] = None,
        center_to_corridor: bool = False,
    ) -> "TwoScaleThermalConfig":
        """Convenience constructor accepting user corridor bounds in °C."""
        return cls(
            t_end_hr=t_end_hr,
            dt_hr=dt_hr,
            T_in_min_K=float(T_in_min_C) + CELSIUS_TO_KELVIN,
            T_in_max_K=float(T_in_max_C) + CELSIUS_TO_KELVIN,
            T_out_min_K=float(T_out_min_C) + CELSIUS_TO_KELVIN,
            T_out_max_K=float(T_out_max_C) + CELSIUS_TO_KELVIN,
            start_hour=start_hour,
            steady_prefix_hr=steady_prefix_hr,
            ramp_duration_hr=ramp_duration_hr,
            stochastic_scale=stochastic_scale,
            seed=seed,
            center_to_corridor=center_to_corridor,
        )


@dataclass
class TwoScaleThermalTrajectory:
    """
    Output payload from ``TwoScaleThermalModel.generate()``.

    Contains discrete hourly/sampled arrays in K (and convenience °C properties),
    latent factor realizations ``W_latent``, ``u_in_latent``, ``u_out_latent``,
    and C^2-smooth, strictly corridor-bounded simulation callables taking ``t`` [s].
    """

    t_hours: np.ndarray
    t_sec: np.ndarray
    T_in_K: np.ndarray
    T_out_K: np.ndarray
    T_in_synoptic_K: np.ndarray
    T_out_synoptic_K: np.ndarray
    T_in_diurnal_K: np.ndarray
    T_out_diurnal_K: np.ndarray
    W_latent: np.ndarray
    u_in_latent: np.ndarray
    u_out_latent: np.ndarray
    T_in_func: BoundedThermalCallable
    T_out_func: BoundedThermalCallable
    T_in_synoptic_func: BoundedThermalCallable
    T_out_synoptic_func: BoundedThermalCallable
    params: TwoScaleThermalParams
    config: TwoScaleThermalConfig

    @property
    def T_in_C(self) -> np.ndarray:
        return self.T_in_K - CELSIUS_TO_KELVIN

    @property
    def T_out_C(self) -> np.ndarray:
        return self.T_out_K - CELSIUS_TO_KELVIN

    @property
    def T_in_synoptic_C(self) -> np.ndarray:
        return self.T_in_synoptic_K - CELSIUS_TO_KELVIN

    @property
    def T_out_synoptic_C(self) -> np.ndarray:
        return self.T_out_synoptic_K - CELSIUS_TO_KELVIN

    def to_boundary_kwargs(self) -> Dict[str, Callable[[float], float]]:
        """Return kwargs compatible with ``BoundaryConditions``."""
        return {
            "Tinlet_func": self.T_in_func,
            "Toutlet_func": self.T_out_func,
            "Tinlet_synoptic_func": self.T_in_synoptic_func,
            "Toutlet_synoptic_func": self.T_out_synoptic_func,
        }


class TwoScaleThermalModel:
    """
    Benth-type Two-Scale Latent-Factor thermal boundary generator.

    Produces physically coupled inlet and outlet temperature
    trajectories driven by a 2-harmonic diurnal cycle, shared regional Saharan
    synoptic weather W(t), and independent local station inertia u_j(t).
    """

    def __init__(self, params: Optional[TwoScaleThermalParams] = None) -> None:
        self.params: TwoScaleThermalParams = (
            TwoScaleThermalParams.default_trunkline() if params is None else params
        )

    @classmethod
    def fit_from_dataframe(
        cls,
        df: pd.DataFrame,
        **kwargs: Any,
    ) -> "TwoScaleThermalModel":
        """Fit a ``TwoScaleThermalModel`` directly from a field SCADA DataFrame."""
        return cls(TwoScaleThermalParams.fit_from_dataframe(df, **kwargs))

    @classmethod
    def fit_from_csv(
        cls,
        csv_path: Union[str, Path],
        **kwargs: Any,
    ) -> "TwoScaleThermalModel":
        """Fit a ``TwoScaleThermalModel`` directly from a field SCADA CSV path."""
        return cls(TwoScaleThermalParams.fit_from_csv(csv_path, **kwargs))

    def _resolve_baseline(
        self,
        mu_param: float,
        t_min: float,
        t_max: float,
        center_to_corridor: bool,
    ) -> float:
        """Select operating baseline strictly inside (t_min, t_max)."""
        mid = 0.5 * (t_min + t_max)
        if center_to_corridor:
            return mid
        margin = 0.02 * (t_max - t_min)
        if (t_min + margin) <= mu_param <= (t_max - margin):
            return float(mu_param)
        return mid

    def generate(
        self,
        config: Optional[TwoScaleThermalConfig] = None,
        **overrides: Any,
    ) -> TwoScaleThermalTrajectory:
        """
        Generate a coupled inlet/outlet thermal realization and C^2-smooth callables.

        Parameters
        ----------
        config : TwoScaleThermalConfig, optional
            Scenario corridor, timing, stochastic scale, and RNG seed settings.
        **overrides :
            Optional field overrides merged into ``config`` (or default config).
        """
        if config is None:
            cfg = TwoScaleThermalConfig(**overrides)
        elif overrides:
            base_dict = asdict(config)
            base_dict.update(overrides)
            cfg = TwoScaleThermalConfig(**base_dict)
        else:
            cfg = config

        p = self.params
        dt_hr = float(cfg.dt_hr)
        if cfg.t_end_hr <= 0.0:
            t_hours = np.array([0.0, dt_hr], dtype=np.float64)
        else:
            n_steps = int(np.floor(cfg.t_end_hr / dt_hr + 1.0e-9))
            t_hours = np.arange(n_steps + 1, dtype=np.float64) * dt_hr
            if t_hours[-1] < cfg.t_end_hr - 1.0e-9:
                t_hours = np.append(t_hours, float(cfg.t_end_hr))
        t_sec = t_hours * SECONDS_PER_HOUR

        n_pts = t_hours.size
        rng = np.random.default_rng(cfg.seed)

        # Simulate continuous-time OU latent processes exactly over each step dt_k
        W = np.zeros(n_pts, dtype=np.float64)
        u_in = np.zeros(n_pts, dtype=np.float64)
        u_out = np.zeros(n_pts, dtype=np.float64)

        var_u1 = p.u_in_stationary_var
        var_u2 = p.u_out_stationary_var

        if cfg.stochastic_scale > 0.0:
            W[0] = rng.normal(0.0, 1.0)
            u_in[0] = rng.normal(0.0, np.sqrt(var_u1))
            u_out[0] = rng.normal(0.0, np.sqrt(var_u2))
            if n_pts > 1:
                eps = rng.normal(0.0, 1.0, size=(n_pts - 1, 3))
                dts = np.diff(t_hours)
                phi_w = np.exp(-dts / max(p.tau_syn_hr, 1.0e-6))
                phi_u1 = np.exp(-dts / max(p.tau_loc_in_hr, 1.0e-6))
                phi_u2 = np.exp(-dts / max(p.tau_loc_out_hr, 1.0e-6))
                sw = np.sqrt(np.maximum(1.0 - phi_w * phi_w, 0.0))
                su1 = np.sqrt(np.maximum(var_u1 * (1.0 - phi_u1 * phi_u1), 0.0))
                su2 = np.sqrt(np.maximum(var_u2 * (1.0 - phi_u2 * phi_u2), 0.0))
                for k in range(n_pts - 1):
                    W[k + 1] = phi_w[k] * W[k] + sw[k] * eps[k, 0]
                    u_in[k + 1] = phi_u1[k] * u_in[k] + su1[k] * eps[k, 1]
                    u_out[k + 1] = phi_u2[k] * u_out[k] + su2[k] * eps[k, 2]

        mu_in_base = self._resolve_baseline(
            p.mu_in_K, cfg.T_in_min_K, cfg.T_in_max_K, cfg.center_to_corridor
        )
        mu_out_base = self._resolve_baseline(
            p.mu_out_K, cfg.T_out_min_K, cfg.T_out_max_K, cfg.center_to_corridor
        )

        # Build C^2 CubicSpline interpolants for latent stochastic components
        eta_in_knots = p.lambda_in_K * W + u_in
        eta_out_knots = p.lambda_out_K * W + u_out
        syn_in_knots = p.lambda_in_K * W
        syn_out_knots = p.lambda_out_K * W

        hold_sec = cfg.steady_prefix_hr * SECONDS_PER_HOUR
        ramp_sec = cfg.ramp_duration_hr * SECONDS_PER_HOUR

        T_in_func = BoundedThermalCallable(
            mu_base_K=mu_in_base,
            T_min_K=cfg.T_in_min_K,
            T_max_K=cfg.T_in_max_K,
            harm=p.inlet_harm,
            start_hour=cfg.start_hour,
            hold_sec=hold_sec,
            ramp_sec=ramp_sec,
            stochastic_scale=cfg.stochastic_scale,
            eta_spline=ClampedSplineCallable(t_sec, eta_in_knots),
        )
        T_out_func = BoundedThermalCallable(
            mu_base_K=mu_out_base,
            T_min_K=cfg.T_out_min_K,
            T_max_K=cfg.T_out_max_K,
            harm=p.outlet_harm,
            start_hour=cfg.start_hour,
            hold_sec=hold_sec,
            ramp_sec=ramp_sec,
            stochastic_scale=cfg.stochastic_scale,
            eta_spline=ClampedSplineCallable(t_sec, eta_out_knots),
        )
        T_in_synoptic_func = BoundedThermalCallable(
            mu_base_K=mu_in_base,
            T_min_K=cfg.T_in_min_K,
            T_max_K=cfg.T_in_max_K,
            harm=None,
            start_hour=cfg.start_hour,
            hold_sec=hold_sec,
            ramp_sec=ramp_sec,
            stochastic_scale=cfg.stochastic_scale,
            eta_spline=ClampedSplineCallable(t_sec, syn_in_knots),
        )
        T_out_synoptic_func = BoundedThermalCallable(
            mu_base_K=mu_out_base,
            T_min_K=cfg.T_out_min_K,
            T_max_K=cfg.T_out_max_K,
            harm=None,
            start_hour=cfg.start_hour,
            hold_sec=hold_sec,
            ramp_sec=ramp_sec,
            stochastic_scale=cfg.stochastic_scale,
            eta_spline=ClampedSplineCallable(t_sec, syn_out_knots),
        )

        # Sample exact arrays directly from the callables for 100% consistency
        T_in_K = np.asarray(T_in_func(t_sec), dtype=np.float64)
        T_out_K = np.asarray(T_out_func(t_sec), dtype=np.float64)
        T_in_syn_K = np.asarray(T_in_synoptic_func(t_sec), dtype=np.float64)
        T_out_syn_K = np.asarray(T_out_synoptic_func(t_sec), dtype=np.float64)

        clock_h = cfg.start_hour + t_hours
        g_vals, _ = _quintic_ramp_and_deriv_sec(t_sec, hold_sec, ramp_sec)
        T_in_diurnal_K = mu_in_base + g_vals * np.asarray(p.diurnal_in(clock_h), dtype=np.float64)
        T_out_diurnal_K = mu_out_base + g_vals * np.asarray(p.diurnal_out(clock_h), dtype=np.float64)

        return TwoScaleThermalTrajectory(
            t_hours=t_hours,
            t_sec=t_sec,
            T_in_K=T_in_K,
            T_out_K=T_out_K,
            T_in_synoptic_K=T_in_syn_K,
            T_out_synoptic_K=T_out_syn_K,
            T_in_diurnal_K=T_in_diurnal_K,
            T_out_diurnal_K=T_out_diurnal_K,
            W_latent=W,
            u_in_latent=u_in,
            u_out_latent=u_out,
            T_in_func=T_in_func,
            T_out_func=T_out_func,
            T_in_synoptic_func=T_in_synoptic_func,
            T_out_synoptic_func=T_out_synoptic_func,
            params=p,
            config=cfg,
        )


def generate_twoscale_thermal_profile(
    config: Optional[TwoScaleThermalConfig] = None,
    params: Optional[TwoScaleThermalParams] = None,
    **kwargs: Any,
) -> TwoScaleThermalTrajectory:
    """Module-level convenience wrapper for ``TwoScaleThermalModel(params).generate(config, **kwargs)``."""
    return TwoScaleThermalModel(params=params).generate(config=config, **kwargs)


# ---------------------------------------------------------------------------
# Section 2.2B: Causal 3-State Kalman Temperature Forecaster
# ---------------------------------------------------------------------------

@dataclass
class KalmanThermalForecast:
    """
    Strictly causal look-ahead temperature forecast payload from ``KalmanThermalForecaster``.

    For ``t <= t0_hr`` (``~forecast_mask``): contains realized SCADA telemetry (std = 0).
    For ``t > t0_hr`` (``forecast_mask``): contains analytical Kalman look-ahead mean
    and symmetric ``confidence`` (default 90%) prediction intervals.

    All simulation callables (``T_in_func``, ``T_out_func``, ``T_in_synoptic_func``,
    ``T_out_synoptic_func``) are constructed strictly from causal data (``t <= t0_hr``)
    plus the analytical Kalman forecast, guaranteeing zero leakage of future SCADA rows.
    """

    t0_hr: float
    t_hours: np.ndarray
    t_sec: np.ndarray
    forecast_mask: np.ndarray
    confidence: float
    T_in_mean_K: np.ndarray
    T_out_mean_K: np.ndarray
    T_in_std_K: np.ndarray
    T_out_std_K: np.ndarray
    T_in_lower_90_K: np.ndarray
    T_in_upper_90_K: np.ndarray
    T_out_lower_90_K: np.ndarray
    T_out_upper_90_K: np.ndarray
    T_in_synoptic_K: np.ndarray
    T_out_synoptic_K: np.ndarray
    T_in_func: ClampedSplineCallable
    T_out_func: ClampedSplineCallable
    T_in_synoptic_func: ClampedSplineCallable
    T_out_synoptic_func: ClampedSplineCallable
    filtered_state_t0: np.ndarray
    filtered_cov_t0: np.ndarray
    params: TwoScaleThermalParams
    T_in_oracle_K: Optional[np.ndarray] = None
    T_out_oracle_K: Optional[np.ndarray] = None
    T_in_oracle_func: Optional[ClampedSplineCallable] = None
    T_out_oracle_func: Optional[ClampedSplineCallable] = None

    # --- Convenience Celsius properties for plotting ---
    @property
    def T_in_mean_C(self) -> np.ndarray:
        return self.T_in_mean_K - CELSIUS_TO_KELVIN

    @property
    def T_out_mean_C(self) -> np.ndarray:
        return self.T_out_mean_K - CELSIUS_TO_KELVIN

    @property
    def T_in_lower_90_C(self) -> np.ndarray:
        return self.T_in_lower_90_K - CELSIUS_TO_KELVIN

    @property
    def T_in_upper_90_C(self) -> np.ndarray:
        return self.T_in_upper_90_K - CELSIUS_TO_KELVIN

    @property
    def T_out_lower_90_C(self) -> np.ndarray:
        return self.T_out_lower_90_K - CELSIUS_TO_KELVIN

    @property
    def T_out_upper_90_C(self) -> np.ndarray:
        return self.T_out_upper_90_K - CELSIUS_TO_KELVIN

    @property
    def T_in_oracle_C(self) -> Optional[np.ndarray]:
        return None if self.T_in_oracle_K is None else self.T_in_oracle_K - CELSIUS_TO_KELVIN

    @property
    def T_out_oracle_C(self) -> Optional[np.ndarray]:
        return None if self.T_out_oracle_K is None else self.T_out_oracle_K - CELSIUS_TO_KELVIN

    # --- Convenience forecast-only (t > t0) slices ---
    @property
    def forecast_t_hours(self) -> np.ndarray:
        return self.t_hours[self.forecast_mask]

    @property
    def forecast_T_in_mean_K(self) -> np.ndarray:
        return self.T_in_mean_K[self.forecast_mask]

    @property
    def forecast_T_out_mean_K(self) -> np.ndarray:
        return self.T_out_mean_K[self.forecast_mask]

    @property
    def forecast_T_in_std_K(self) -> np.ndarray:
        return self.T_in_std_K[self.forecast_mask]

    @property
    def forecast_T_out_std_K(self) -> np.ndarray:
        return self.T_out_std_K[self.forecast_mask]

    @property
    def forecast_T_in_lower_90_K(self) -> np.ndarray:
        return self.T_in_lower_90_K[self.forecast_mask]

    @property
    def forecast_T_in_upper_90_K(self) -> np.ndarray:
        return self.T_in_upper_90_K[self.forecast_mask]

    @property
    def forecast_T_out_lower_90_K(self) -> np.ndarray:
        return self.T_out_lower_90_K[self.forecast_mask]

    @property
    def forecast_T_out_upper_90_K(self) -> np.ndarray:
        return self.T_out_upper_90_K[self.forecast_mask]

    def to_boundary_kwargs(self, *, use_oracle: bool = False) -> Dict[str, Callable[[float], float]]:
        """
        Return kwargs compatible with ``BoundaryConditions``.

        By default returns the strictly causal Kalman look-ahead callables.
        Pass ``use_oracle=True`` only for offline oracle-vs-Kalman comparison
        when oracle telemetry was provided.
        """
        if use_oracle:
            if self.T_in_oracle_func is None or self.T_out_oracle_func is None:
                raise ValueError("Oracle callables are not populated on this forecast object.")
            t_in_syn_o = extract_synoptic_series(self.t_sec, self.T_in_oracle_K, window_hours=24.0, method="causal_ma")
            t_out_syn_o = extract_synoptic_series(self.t_sec, self.T_out_oracle_K, window_hours=24.0, method="causal_ma")
            return {
                "Tinlet_func": self.T_in_oracle_func,
                "Toutlet_func": self.T_out_oracle_func,
                "Tinlet_synoptic_func": ClampedSplineCallable(self.t_sec, t_in_syn_o),
                "Toutlet_synoptic_func": ClampedSplineCallable(self.t_sec, t_out_syn_o),
            }
        return {
            "Tinlet_func": self.T_in_func,
            "Toutlet_func": self.T_out_func,
            "Tinlet_synoptic_func": self.T_in_synoptic_func,
            "Toutlet_synoptic_func": self.T_out_synoptic_func,
        }


class KalmanThermalForecaster:
    """
    Strictly causal 3-state linear-Gaussian Kalman filter & look-ahead forecaster.

    Latent state vector:
        x_k = [ W_k,  u_in_k,  u_out_k ]^T
    Observation vector (anomalies about mean + 2-harmonic diurnal cycle):
        y_k = [ T_in(t_k) - mu_in - S_in(h_k),  T_out(t_k) - mu_out - S_out(h_k) ]^T
        y_k = H x_k + v_k,   H = [[lambda_in, 1, 0], [lambda_out, 0, 1]]
    """

    def __init__(self, params: Optional[TwoScaleThermalParams] = None) -> None:
        self.params: TwoScaleThermalParams = (
            TwoScaleThermalParams.default_trunkline() if params is None else params
        )

    def _matrices_for_dt(self, dt_hr: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact continuous-time OU transition F(dt) and process noise Q(dt)."""
        p = self.params
        dt = max(float(dt_hr), 0.0)
        phi_w = np.exp(-dt / max(p.tau_syn_hr, 1.0e-6))
        phi_u1 = np.exp(-dt / max(p.tau_loc_in_hr, 1.0e-6))
        phi_u2 = np.exp(-dt / max(p.tau_loc_out_hr, 1.0e-6))

        F = np.diag([phi_w, phi_u1, phi_u2])
        q_s = max(float(p.kalman_q_scale), 1.0e-6)
        Q = q_s * np.diag(
            [
                max(1.0 - phi_w * phi_w, 0.0),
                max(p.u_in_stationary_var * (1.0 - phi_u1 * phi_u1), 0.0),
                max(p.u_out_stationary_var * (1.0 - phi_u2 * phi_u2), 0.0),
            ]
        )
        return F, Q

    def _obs_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return observation matrix H (2x3), noise covariance R (2x2), and prior P0 (3x3)."""
        p = self.params
        H = np.array(
            [
                [p.lambda_in_K, 1.0, 0.0],
                [p.lambda_out_K, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        R = np.diag([p.obs_noise_in_K ** 2, p.obs_noise_out_K ** 2]).astype(np.float64)
        q_s = max(float(p.kalman_q_scale), 1.0e-6)
        P0 = q_s * np.diag([1.0, p.u_in_stationary_var, p.u_out_stationary_var]).astype(np.float64)
        return H, R, P0

    def filter(
        self,
        t_hours: np.ndarray,
        T_in_K: np.ndarray,
        T_out_K: np.ndarray,
        *,
        start_hour: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        Run the strictly causal Kalman filter forward through ``(t_hours, T_in_K, T_out_K)``.

        Returns
        -------
        dict
            ``x_filt`` (N, 3), ``P_filt`` (N, 3, 3), ``innovations`` (N, 2),
            ``S_innov`` (N, 2, 2), and ``nis`` (N,).
        """
        t_h = np.asarray(t_hours, dtype=np.float64)
        Tin = np.asarray(T_in_K, dtype=np.float64)
        Tout = np.asarray(T_out_K, dtype=np.float64)
        n = t_h.size
        if n == 0 or Tin.size != n or Tout.size != n:
            raise ValueError("t_hours, T_in_K, and T_out_K must be non-empty 1-D arrays of equal length.")

        p = self.params
        clock_h = float(start_hour) + t_h
        Y = np.column_stack(
            [
                Tin - (p.mu_in_K + np.asarray(p.diurnal_in(clock_h), dtype=np.float64)),
                Tout - (p.mu_out_K + np.asarray(p.diurnal_out(clock_h), dtype=np.float64)),
            ]
        )

        H, R, P0 = self._obs_matrices()
        I3 = np.eye(3, dtype=np.float64)

        x_filt = np.zeros((n, 3), dtype=np.float64)
        P_filt = np.zeros((n, 3, 3), dtype=np.float64)
        innovations = np.zeros((n, 2), dtype=np.float64)
        S_innov = np.zeros((n, 2, 2), dtype=np.float64)
        nis = np.zeros(n, dtype=np.float64)

        x = np.zeros(3, dtype=np.float64)
        P = P0.copy()

        for k in range(n):
            if k > 0:
                dt = max(float(t_h[k] - t_h[k - 1]), 0.0)
                F, Q = self._matrices_for_dt(dt)
                x = F @ x
                P = F @ P @ F.T + Q

            v = Y[k] - H @ x
            S = H @ P @ H.T + R
            det_S = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
            if det_S <= 1.0e-18:
                S = S + 1.0e-12 * np.eye(2)
                det_S = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
            inv_S = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]], dtype=np.float64) / det_S

            K = P @ H.T @ inv_S
            x = x + K @ v
            I_KH = I3 - K @ H
            P = I_KH @ P @ I_KH.T + K @ R @ K.T
            P = 0.5 * (P + P.T)

            x_filt[k] = x
            P_filt[k] = P
            innovations[k] = v
            S_innov[k] = S
            nis[k] = float(v @ inv_S @ v)

        return {
            "x_filt": x_filt,
            "P_filt": P_filt,
            "innovations": innovations,
            "S_innov": S_innov,
            "nis": nis,
        }

    def predict_from_state(
        self,
        x_t0: np.ndarray,
        P_t0: np.ndarray,
        t0_hr: float,
        t_future_hr: np.ndarray,
        *,
        start_hour: float = 0.0,
        confidence: float = 0.90,
    ) -> Dict[str, np.ndarray]:
        """
        Analytically roll forward filtered state ``(x_t0, P_t0)`` over arbitrary
        future timestamps ``t_future_hr >= t0_hr``.
        """
        t_fut = np.asarray(t_future_hr, dtype=np.float64)
        n_f = t_fut.size
        p = self.params
        H, R, _ = self._obs_matrices()
        z_crit = float(norm.ppf(0.5 * (1.0 + float(confidence))))

        T_in_mean = np.empty(n_f, dtype=np.float64)
        T_out_mean = np.empty(n_f, dtype=np.float64)
        T_in_std = np.empty(n_f, dtype=np.float64)
        T_out_std = np.empty(n_f, dtype=np.float64)

        x0 = np.asarray(x_t0, dtype=np.float64)
        P0 = np.asarray(P_t0, dtype=np.float64)

        for idx in range(n_f):
            tau = max(float(t_fut[idx] - t0_hr), 0.0)
            F_tau, Q_tau = self._matrices_for_dt(tau)
            x_h = F_tau @ x0
            P_h = F_tau @ P0 @ F_tau.T + Q_tau
            y_h = H @ x_h
            S_y = H @ P_h @ H.T + R

            ch = float(start_hour) + float(t_fut[idx])
            T_in_mean[idx] = p.mu_in_K + float(p.diurnal_in(ch)) + float(y_h[0])
            T_out_mean[idx] = p.mu_out_K + float(p.diurnal_out(ch)) + float(y_h[1])
            T_in_std[idx] = float(np.sqrt(max(S_y[0, 0], 0.0)))
            T_out_std[idx] = float(np.sqrt(max(S_y[1, 1], 0.0)))

        return {
            "T_in_mean_K": T_in_mean,
            "T_out_mean_K": T_out_mean,
            "T_in_std_K": T_in_std,
            "T_out_std_K": T_out_std,
            "T_in_lower_K": T_in_mean - z_crit * T_in_std,
            "T_in_upper_K": T_in_mean + z_crit * T_in_std,
            "T_out_lower_K": T_out_mean - z_crit * T_out_std,
            "T_out_upper_K": T_out_mean + z_crit * T_out_std,
        }

    def forecast_from_scada(
        self,
        t_hours: np.ndarray,
        T_in_K: np.ndarray,
        T_out_K: np.ndarray,
        t0_hr: float,
        *,
        horizon_hr: Optional[float] = None,
        dt_hr: Optional[float] = None,
        start_hour: float = 0.0,
        confidence: float = 0.90,
        include_oracle: bool = False,
    ) -> KalmanThermalForecast:
        """
        Assimilate ONLY rows with ``t_hours <= t0_hr`` and roll forward causally.

        Strict Causality Guarantee:
            Rows with ``t_hours > t0_hr`` are NEVER read by the Kalman filter,
            state rollout, prediction intervals, synoptic extraction, or causal
            ``T_in_func`` / ``T_out_func`` callables. Mutating future SCADA rows
            alters every causal output by identically ``0.0``.
        """
        t_all = np.asarray(t_hours, dtype=np.float64)
        Tin_all = np.asarray(T_in_K, dtype=np.float64)
        Tout_all = np.asarray(T_out_K, dtype=np.float64)
        if t_all.ndim != 1 or Tin_all.size != t_all.size or Tout_all.size != t_all.size:
            raise ValueError("t_hours, T_in_K, and T_out_K must be 1-D arrays of equal length.")

        hist_mask = t_all <= float(t0_hr) + 1.0e-9
        if not np.any(hist_mask):
            raise ValueError(f"No SCADA observations found at or before t0_hr={t0_hr}.")

        # Strictly slice causal history BEFORE any numerical computation
        t_hist = t_all[hist_mask].copy()
        Tin_hist = Tin_all[hist_mask].copy()
        Tout_hist = Tout_all[hist_mask].copy()
        t_origin = float(t_hist[-1])

        step_hr = float(dt_hr) if dt_hr is not None else (
            float(np.median(np.diff(t_hist))) if t_hist.size > 1 else 1.0
        )
        if step_hr <= 0.0 or not np.isfinite(step_hr):
            step_hr = 1.0

        # Determine forecast timestamps using ONLY the time axis (never future temperatures)
        if horizon_hr is None:
            t_fut = t_all[~hist_mask].copy()
        else:
            h_hr = max(float(horizon_hr), 0.0)
            if h_hr == 0.0:
                t_fut = np.empty(0, dtype=np.float64)
            else:
                existing_fut = t_all[(~hist_mask) & (t_all <= t_origin + h_hr + 1.0e-9)]
                if existing_fut.size > 0 and existing_fut[-1] >= t_origin + h_hr - 1.0e-9:
                    t_fut = existing_fut.copy()
                else:
                    n_steps = int(np.floor(h_hr / step_hr + 1.0e-9))
                    t_fut = t_origin + np.arange(1, n_steps + 1, dtype=np.float64) * step_hr
                    if t_fut.size == 0 or t_fut[-1] < t_origin + h_hr - 1.0e-9:
                        t_fut = np.append(t_fut, t_origin + h_hr)

        # Causal Kalman assimilation strictly over t_hist
        filt = self.filter(t_hist, Tin_hist, Tout_hist, start_hour=start_hour)
        x_t0 = filt["x_filt"][-1].copy()
        P_t0 = filt["P_filt"][-1].copy()

        # Analytical roll-forward over t_fut
        if t_fut.size > 0:
            pred = self.predict_from_state(
                x_t0, P_t0, t_origin, t_fut, start_hour=start_hour, confidence=confidence
            )
            t_full = np.concatenate([t_hist, t_fut])
            forecast_mask = np.concatenate(
                [np.zeros(t_hist.size, dtype=bool), np.ones(t_fut.size, dtype=bool)]
            )
            T_in_mean = np.concatenate([Tin_hist, pred["T_in_mean_K"]])
            T_out_mean = np.concatenate([Tout_hist, pred["T_out_mean_K"]])
            T_in_std = np.concatenate([np.zeros(t_hist.size), pred["T_in_std_K"]])
            T_out_std = np.concatenate([np.zeros(t_hist.size), pred["T_out_std_K"]])
            T_in_lo = np.concatenate([Tin_hist, pred["T_in_lower_K"]])
            T_in_hi = np.concatenate([Tin_hist, pred["T_in_upper_K"]])
            T_out_lo = np.concatenate([Tout_hist, pred["T_out_lower_K"]])
            T_out_hi = np.concatenate([Tout_hist, pred["T_out_upper_K"]])
        else:
            t_full = t_hist.copy()
            forecast_mask = np.zeros(t_hist.size, dtype=bool)
            T_in_mean = Tin_hist.copy()
            T_out_mean = Tout_hist.copy()
            T_in_std = np.zeros(t_hist.size, dtype=np.float64)
            T_out_std = np.zeros(t_hist.size, dtype=np.float64)
            T_in_lo = Tin_hist.copy()
            T_in_hi = Tin_hist.copy()
            T_out_lo = Tout_hist.copy()
            T_out_hi = Tout_hist.copy()

        t_sec = t_full * SECONDS_PER_HOUR

        # Strictly causal synoptic trend for pchip_damped_buried (anchored at t=0, continuous across t0)
        T_in_syn = extract_synoptic_series(t_sec, T_in_mean, window_hours=24.0, method="causal_ma")
        T_out_syn = extract_synoptic_series(t_sec, T_out_mean, window_hours=24.0, method="causal_ma")

        T_in_func = ClampedSplineCallable(t_sec, T_in_mean)
        T_out_func = ClampedSplineCallable(t_sec, T_out_mean)
        T_in_syn_func = ClampedSplineCallable(t_sec, T_in_syn)
        T_out_syn_func = ClampedSplineCallable(t_sec, T_out_syn)

        T_in_oracle = None
        T_out_oracle = None
        T_in_oracle_func = None
        T_out_oracle_func = None
        if include_oracle and t_full.size == t_all.size and np.allclose(t_full, t_all, atol=1.0e-9):
            T_in_oracle = Tin_all.copy()
            T_out_oracle = Tout_all.copy()
            T_in_oracle_func = ClampedSplineCallable(t_sec, T_in_oracle)
            T_out_oracle_func = ClampedSplineCallable(t_sec, T_out_oracle)
        elif include_oracle and t_full.size <= t_all.size and np.allclose(t_full, t_all[: t_full.size], atol=1.0e-9):
            T_in_oracle = Tin_all[: t_full.size].copy()
            T_out_oracle = Tout_all[: t_full.size].copy()
            T_in_oracle_func = ClampedSplineCallable(t_sec, T_in_oracle)
            T_out_oracle_func = ClampedSplineCallable(t_sec, T_out_oracle)

        return KalmanThermalForecast(
            t0_hr=t_origin,
            t_hours=t_full,
            t_sec=t_sec,
            forecast_mask=forecast_mask,
            confidence=float(confidence),
            T_in_mean_K=T_in_mean,
            T_out_mean_K=T_out_mean,
            T_in_std_K=T_in_std,
            T_out_std_K=T_out_std,
            T_in_lower_90_K=T_in_lo,
            T_in_upper_90_K=T_in_hi,
            T_out_lower_90_K=T_out_lo,
            T_out_upper_90_K=T_out_hi,
            T_in_synoptic_K=T_in_syn,
            T_out_synoptic_K=T_out_syn,
            T_in_func=T_in_func,
            T_out_func=T_out_func,
            T_in_synoptic_func=T_in_syn_func,
            T_out_synoptic_func=T_out_syn_func,
            filtered_state_t0=x_t0,
            filtered_cov_t0=P_t0,
            params=self.params,
            T_in_oracle_K=T_in_oracle,
            T_out_oracle_K=T_out_oracle,
            T_in_oracle_func=T_in_oracle_func,
            T_out_oracle_func=T_out_oracle_func,
        )

    def forecast_from_dataframe(
        self,
        df: Union[pd.DataFrame, str, Path],
        t0_hr: float,
        *,
        horizon_hr: Optional[float] = None,
        refit_causal: bool = False,
        temp_unit: str = "auto",
        start_hour: Optional[float] = None,
        confidence: float = 0.90,
        include_oracle: bool = True,
    ) -> KalmanThermalForecast:
        """
        Load SCADA DataFrame/CSV and generate a strictly causal look-ahead forecast.

        If ``refit_causal=True``, parameters are re-fitted strictly on the
        historical slice ``t <= t0_hr`` before filtering and forecasting.
        """
        parsed = load_scada_thermal_dataframe(df, temp_unit=temp_unit, start_hour=start_hour)
        t_h = parsed["t_hours"]
        hist_mask = t_h <= float(t0_hr) + 1.0e-9
        if not np.any(hist_mask):
            raise ValueError(f"No SCADA rows at or before t0_hr={t0_hr}.")

        forecaster = self
        if refit_causal:
            hist_df = pd.DataFrame(
                {
                    "t_hours": t_h[hist_mask],
                    "T_in_K": parsed["T_in_K"][hist_mask],
                    "T_out_K": parsed["T_out_K"][hist_mask],
                }
            )
            causal_params = TwoScaleThermalParams.fit_from_dataframe(
                hist_df,
                temp_unit="K",
                start_hour=parsed["start_hour"],
            )
            forecaster = KalmanThermalForecaster(causal_params)

        return forecaster.forecast_from_scada(
            t_hours=t_h,
            T_in_K=parsed["T_in_K"],
            T_out_K=parsed["T_out_K"],
            t0_hr=t0_hr,
            horizon_hr=horizon_hr,
            dt_hr=parsed["dt_hr"],
            start_hour=parsed["start_hour"],
            confidence=confidence,
            include_oracle=include_oracle,
        )


# ---------------------------------------------------------------------------
# Section 2.2C: Spatial Thermal Coupling Helpers (pchip_instant vs buried)
# ---------------------------------------------------------------------------

def compute_buried_damping_weights(
    s_nodes: np.ndarray,
    decay_length_frac: float = 0.04,
) -> np.ndarray:
    """
    Compute spatial station-exposure weights alpha(s) in [0, 1] for ``pchip_damped_buried``.

    - At above-ground stations s = 0 (Inlet) and s = 1 (Outlet): alpha(0) = alpha(1) = 1.0
      exactly, preserving full diurnal + local station temperature fluctuations.
    - Across the deep-buried interior (0 < s < 1): alpha(s) decays exponentially with
      characteristic thermal entry length ``decay_length_frac * L`` (~18 km at 0.04),
      driving interior PCHIP nodes smoothly with the 24-hour low-pass synoptic component
      and suppressing artificial mid-line diurnal density breathing.
    """
    s = np.clip(np.asarray(s_nodes, dtype=np.float64), 0.0, 1.0)
    lam = max(float(decay_length_frac), 1.0e-4)
    e_end = float(np.exp(-1.0 / lam))
    weights = np.exp(-s / lam) + np.exp(-(1.0 - s) / lam) - e_end
    return np.clip(weights, 0.0, 1.0)


def compute_spatial_temperature_profile(
    f_shape: np.ndarray,
    T_in: float,
    T_out: float,
    *,
    thermal_mode: str = "pchip_instant",
    T_in_syn: Optional[float] = None,
    T_out_syn: Optional[float] = None,
    damping_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluate the 1-D nodal temperature profile T_nodes [K] along the pipeline.

    Designed for minimal overhead inside the ODE RHS (pure vectorized NumPy):
      - ``"pchip_instant"``:
            T_i(t) = T_in(t) + f_shape_i * (T_out(t) - T_in(t))
      - ``"pchip_damped_buried"``:
            T_inst_i = T_in(t) + f_shape_i * (T_out(t) - T_in(t))
            T_syn_i  = T_in_syn(t) + f_shape_i * (T_out_syn(t) - T_in_syn(t))
            T_i(t)   = T_syn_i + alpha_i * (T_inst_i - T_syn_i)
        If ``T_in_syn`` or ``T_out_syn`` is omitted, safely falls back to ``T_in``/``T_out``.
    """
    T_inst = float(T_in) + f_shape * (float(T_out) - float(T_in))
    if thermal_mode == "pchip_instant":
        return T_inst
    if thermal_mode != "pchip_damped_buried":
        raise ValueError(
            f"Unknown thermal_mode={thermal_mode!r}; expected one of {VALID_THERMAL_MODES}."
        )
    if T_in_syn is None or T_out_syn is None:
        return T_inst
    T_syn = float(T_in_syn) + f_shape * (float(T_out_syn) - float(T_in_syn))
    if damping_weights is None:
        s_nodes = np.linspace(0.0, 1.0, len(f_shape), dtype=np.float64)
        damping_weights = compute_buried_damping_weights(s_nodes)
    return T_syn + damping_weights * (T_inst - T_syn)


def extract_synoptic_series(
    t_sec: np.ndarray,
    values: np.ndarray,
    *,
    window_hours: float = 24.0,
    method: str = "causal_ma",
) -> np.ndarray:
    """
    Extract the slow 24-hour low-pass / synoptic trend from a sampled temperature series.

    Methods
    -------
    - ``"causal_ma"`` (default): Strictly causal trailing moving average over
      ``window_hours`` (exact notch filter removing 24 h and 12 h diurnal harmonics,
      zero future leakage, anchored exactly at ``out[0] == values[0]`` to avoid any
      initial steady-state discontinuity at t = 0).
    - ``"causal_ema"``: Strictly causal first-order exponential low-pass filter with
      time constant ``tau = window_hours`` initialized at ``values[0]``.
    - ``"centered_ma"``: Non-causal symmetric centered moving average (for offline
      spectral diagnostics only).
    """
    t_arr = np.asarray(t_sec, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    n = v_arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1 or window_hours <= 0.0:
        return v_arr.copy()

    dt_sec = float(np.median(np.diff(t_arr))) if n > 1 else SECONDS_PER_HOUR
    if dt_sec <= 0.0 or not np.isfinite(dt_sec):
        dt_sec = SECONDS_PER_HOUR
    win_sec = float(window_hours) * SECONDS_PER_HOUR

    if method == "causal_ma":
        # Exact time-aware trailing moving average (O(N) two-pointer or uniform cumsum)
        uniform = bool(np.allclose(np.diff(t_arr), dt_sec, rtol=1.0e-3, atol=1.0e-3))
        if uniform:
            win_pts = max(1, int(round(win_sec / dt_sec)))
            csum = np.concatenate([[0.0], np.cumsum(v_arr)])
            idx = np.arange(n)
            start = np.maximum(0, idx - win_pts + 1)
            counts = (idx - start + 1).astype(np.float64)
            return (csum[idx + 1] - csum[start]) / counts
        out = np.empty(n, dtype=np.float64)
        left = 0
        running_sum = 0.0
        for right in range(n):
            running_sum += v_arr[right]
            while left < right and (t_arr[right] - t_arr[left]) > win_sec + 1.0e-9:
                running_sum -= v_arr[left]
                left += 1
            out[right] = running_sum / float(right - left + 1)
        return out

    if method == "causal_ema":
        out = np.empty(n, dtype=np.float64)
        out[0] = v_arr[0]
        for k in range(1, n):
            dt_k = max(float(t_arr[k] - t_arr[k - 1]), 0.0)
            a = 1.0 - float(np.exp(-dt_k / win_sec))
            out[k] = (1.0 - a) * out[k - 1] + a * v_arr[k]
        return out

    if method == "centered_ma":
        win_pts = max(1, int(round(win_sec / dt_sec)))
        return (
            pd.Series(v_arr)
            .rolling(window=win_pts, center=True, min_periods=1)
            .mean()
            .to_numpy(dtype=np.float64)
        )

    raise ValueError(
        f"Unknown synoptic extraction method={method!r}; use 'causal_ma', 'causal_ema', or 'centered_ma'."
    )


def build_synoptic_boundary_callables(
    T_in_func: Callable[[float], float],
    T_out_func: Callable[[float], float],
    t_end: float,
    *,
    dt_sample: float = 3600.0,
    window_hours: float = 24.0,
    method: str = "causal_ma",
) -> Tuple[ClampedSplineCallable, ClampedSplineCallable]:
    """
    Precompute fast CubicSpline synoptic boundary callables ONCE before ODE integration.

    Used by ``engine/simulation.py`` when ``thermal_mode == "pchip_damped_buried"``
    and ``BoundaryConditions.Tinlet_synoptic_func`` / ``Toutlet_synoptic_func`` were
    not explicitly supplied. Constant temperature boundaries collapse immediately to
    O(1) constant callables.
    """
    t_end_f = max(float(t_end), 0.0)
    dt_s = max(float(dt_sample), 60.0)
    if t_end_f <= 0.0:
        t_grid = np.array([0.0, dt_s], dtype=np.float64)
    else:
        n_steps = max(2, int(np.ceil(t_end_f / dt_s)))
        t_grid = np.linspace(0.0, t_end_f, n_steps + 1, dtype=np.float64)

    T_in_vals = np.array([float(T_in_func(float(t))) for t in t_grid], dtype=np.float64)
    T_out_vals = np.array([float(T_out_func(float(t))) for t in t_grid], dtype=np.float64)

    T_in_syn = extract_synoptic_series(t_grid, T_in_vals, window_hours=window_hours, method=method)
    T_out_syn = extract_synoptic_series(t_grid, T_out_vals, window_hours=window_hours, method=method)

    return ClampedSplineCallable(t_grid, T_in_syn), ClampedSplineCallable(t_grid, T_out_syn)


# ---------------------------------------------------------------------------
# Quantitative Verification & Benchmark 5 Evaluation Helpers
# ---------------------------------------------------------------------------

def _psd_band_shares(series: np.ndarray, dt_hr: float = 1.0) -> Dict[str, float]:
    """Compute normalized periodogram power shares in synoptic (<1/30h), 24h, and 12h bands."""
    y = np.asarray(series, dtype=np.float64)
    y = y - np.mean(y)
    freqs = np.fft.rfftfreq(y.size, d=dt_hr)
    psd = np.abs(np.fft.rfft(y)) ** 2
    psd[0] = 0.0
    total = float(np.sum(psd))
    if total <= 1.0e-18:
        return {"synoptic": 0.0, "diurnal_24h": 0.0, "semidiurnal_12h": 0.0, "high_freq": 0.0}
    syn = float(np.sum(psd[(freqs > 0.0) & (freqs < 1.0 / 30.0)]) / total)
    b24 = float(np.sum(psd[(freqs >= 1.0 / 30.0) & (freqs <= 1.0 / 18.0)]) / total)
    b12 = float(np.sum(psd[(freqs >= 1.0 / 15.0) & (freqs <= 1.0 / 9.0)]) / total)
    other = max(0.0, 1.0 - syn - b24 - b12)
    return {
        "synoptic": syn,
        "diurnal_24h": b24,
        "semidiurnal_12h": b12,
        "high_freq": other,
    }


def _single_series_thermal_metrics(
    T_in: np.ndarray,
    T_out: np.ndarray,
    dt_hr: float = 1.0,
) -> Dict[str, Any]:
    """Compute marginal stds, median daily spreads, P95 slew rates, lag-0 corr, and PSD shares."""
    a_in = np.asarray(T_in, dtype=np.float64)
    a_out = np.asarray(T_out, dtype=np.float64)
    pts_per_day = max(2, int(round(24.0 / dt_hr)))
    n_days = a_in.size // pts_per_day

    if n_days >= 1:
        spreads_in = [
            float(np.max(a_in[d * pts_per_day : (d + 1) * pts_per_day]) - np.min(a_in[d * pts_per_day : (d + 1) * pts_per_day]))
            for d in range(n_days)
        ]
        spreads_out = [
            float(np.max(a_out[d * pts_per_day : (d + 1) * pts_per_day]) - np.min(a_out[d * pts_per_day : (d + 1) * pts_per_day]))
            for d in range(n_days)
        ]
        med_spread_in = float(np.median(spreads_in))
        med_spread_out = float(np.median(spreads_out))
    else:
        med_spread_in = float(np.max(a_in) - np.min(a_in))
        med_spread_out = float(np.max(a_out) - np.min(a_out))

    slew_in = np.abs(np.diff(a_in)) / dt_hr
    slew_out = np.abs(np.diff(a_out)) / dt_hr
    std_in = float(np.std(a_in, ddof=1)) if a_in.size > 1 else 0.0
    std_out = float(np.std(a_out, ddof=1)) if a_out.size > 1 else 0.0
    corr = (
        float(np.corrcoef(a_in, a_out)[0, 1])
        if (std_in > 1.0e-12 and std_out > 1.0e-12)
        else 0.0
    )

    return {
        "std_in_K": std_in,
        "std_out_K": std_out,
        "median_daily_spread_in_K": med_spread_in,
        "median_daily_spread_out_K": med_spread_out,
        "p95_hourly_slew_in_K_hr": float(np.percentile(slew_in, 95)) if slew_in.size else 0.0,
        "p95_hourly_slew_out_K_hr": float(np.percentile(slew_out, 95)) if slew_out.size else 0.0,
        "lag0_cross_correlation": corr,
        "psd_shares_in": _psd_band_shares(a_in, dt_hr=dt_hr),
        "psd_shares_out": _psd_band_shares(a_out, dt_hr=dt_hr),
    }


def evaluate_thermal_ensemble_stats(
    T_in_samples: np.ndarray,
    T_out_samples: np.ndarray,
    *,
    dt_hr: float = 1.0,
) -> Dict[str, Any]:
    """
    Aggregate Benchmark 5 generative fidelity statistics across a 1-D series or
    2-D ensemble matrix of shape ``(n_draws, n_times)``.
    """
    in_2d = np.atleast_2d(np.asarray(T_in_samples, dtype=np.float64))
    out_2d = np.atleast_2d(np.asarray(T_out_samples, dtype=np.float64))
    if in_2d.shape != out_2d.shape:
        raise ValueError(f"Shape mismatch: {in_2d.shape} vs {out_2d.shape}")

    per_draw = [
        _single_series_thermal_metrics(in_2d[i], out_2d[i], dt_hr=dt_hr)
        for i in range(in_2d.shape[0])
    ]

    scalar_keys = (
        "std_in_K",
        "std_out_K",
        "median_daily_spread_in_K",
        "median_daily_spread_out_K",
        "p95_hourly_slew_in_K_hr",
        "p95_hourly_slew_out_K_hr",
        "lag0_cross_correlation",
    )
    summary: Dict[str, Any] = {"n_draws": int(in_2d.shape[0])}
    for k in scalar_keys:
        vals = np.array([m[k] for m in per_draw], dtype=np.float64)
        summary[k] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0

    for station in ("in", "out"):
        band_summary: Dict[str, float] = {}
        for band in ("synoptic", "diurnal_24h", "semidiurnal_12h", "high_freq"):
            vals = [m[f"psd_shares_{station}"][band] for m in per_draw]
            band_summary[band] = float(np.mean(vals))
        summary[f"psd_shares_{station}"] = band_summary

    return summary


def evaluate_kalman_oos(
    source: Union[str, Path, pd.DataFrame, Mapping[str, Any]],
    *,
    params: Optional[TwoScaleThermalParams] = None,
    horizons_hr: Sequence[int] = (1, 6, 24, 48, 168),
    target_start_hr: float = 240.0,
    refit_causal: bool = False,
    confidence: float = 0.90,
) -> Dict[str, Any]:
    """
    Evaluate out-of-sample Kalman forecast RMSE and empirical prediction-interval
    coverage over target timestamps ``t >= target_start_hr`` (Days 10-15 on the
    371-hour archive) across all requested lead horizons.

    Parameters
    ----------
    source : path, DataFrame, or dict from ``load_scada_thermal_dataframe``
    params : TwoScaleThermalParams, optional
        Model parameters (defaults to calibrated trunkline archive parameters;
        ignored if ``refit_causal=True``, which fits strictly on ``t < target_start_hr``).
    horizons_hr : sequence of int
        Forecast lead times in hours (default ``(1, 6, 24, 48, 168)``).
    target_start_hr : float
        Start of out-of-sample target evaluation window in hours (default ``240.0`` = Day 10).
    refit_causal : bool
        If True, fit ``TwoScaleThermalParams`` strictly on ``t < target_start_hr``.
    confidence : float
        Nominal prediction interval level (default ``0.90``).
    """
    if isinstance(source, Mapping) and "t_hours" in source and "T_in_K" in source and "T_out_K" in source:
        parsed = dict(source)
        parsed.setdefault("start_hour", 0.0)
        parsed.setdefault("dt_hr", float(np.median(np.diff(parsed["t_hours"]))) if len(parsed["t_hours"]) > 1 else 1.0)
    else:
        parsed = load_scada_thermal_dataframe(source)

    t_h = np.asarray(parsed["t_hours"], dtype=np.float64)
    T_in = np.asarray(parsed["T_in_K"], dtype=np.float64)
    T_out = np.asarray(parsed["T_out_K"], dtype=np.float64)
    start_hour = float(parsed["start_hour"])
    dt_hr = float(parsed["dt_hr"])
    n = t_h.size

    if refit_causal:
        train_mask = t_h < float(target_start_hr) - 1.0e-9
        if np.sum(train_mask) < 24:
            raise ValueError(f"Insufficient training samples before target_start_hr={target_start_hr}.")
        train_df = pd.DataFrame(
            {
                "t_hours": t_h[train_mask],
                "T_in_K": T_in[train_mask],
                "T_out_K": T_out[train_mask],
            }
        )
        used_params = TwoScaleThermalParams.fit_from_dataframe(
            train_df, temp_unit="K", start_hour=start_hour
        )
    else:
        used_params = TwoScaleThermalParams.default_trunkline() if params is None else params

    forecaster = KalmanThermalForecaster(used_params)
    filt = forecaster.filter(t_h, T_in, T_out, start_hour=start_hour)
    x_filt = filt["x_filt"]
    P_filt = filt["P_filt"]
    H, R, _ = forecaster._obs_matrices()
    z_crit = float(norm.ppf(0.5 * (1.0 + float(confidence))))

    target_indices = np.where(t_h >= float(target_start_hr) - 1.0e-9)[0]
    if target_indices.size == 0:
        raise ValueError(f"No evaluation timestamps found at or after target_start_hr={target_start_hr}.")

    horizons_report: Dict[str, Dict[str, float]] = {}
    for hor in horizons_hr:
        hor_steps = max(1, int(round(float(hor) / dt_hr)))
        err_in_list = []
        err_out_list = []
        cov_in_list = []
        cov_out_list = []

        for idx_tar in target_indices:
            idx_0 = int(idx_tar) - hor_steps
            if idx_0 < 0:
                continue
            tau = float(t_h[idx_tar] - t_h[idx_0])
            F_tau, Q_tau = forecaster._matrices_for_dt(tau)
            x_h = F_tau @ x_filt[idx_0]
            P_h = F_tau @ P_filt[idx_0] @ F_tau.T + Q_tau
            y_h = H @ x_h
            S_y = H @ P_h @ H.T + R

            ch = start_hour + float(t_h[idx_tar])
            pred_in = used_params.mu_in_K + float(used_params.diurnal_in(ch)) + float(y_h[0])
            pred_out = used_params.mu_out_K + float(used_params.diurnal_out(ch)) + float(y_h[1])
            std_in = float(np.sqrt(max(S_y[0, 0], 0.0)))
            std_out = float(np.sqrt(max(S_y[1, 1], 0.0)))

            e_in = float(T_in[idx_tar] - pred_in)
            e_out = float(T_out[idx_tar] - pred_out)
            err_in_list.append(e_in)
            err_out_list.append(e_out)
            cov_in_list.append(abs(e_in) <= z_crit * std_in)
            cov_out_list.append(abs(e_out) <= z_crit * std_out)

        if not err_in_list:
            continue

        e_in_arr = np.asarray(err_in_list, dtype=np.float64)
        e_out_arr = np.asarray(err_out_list, dtype=np.float64)
        c_in = float(np.mean(cov_in_list))
        c_out = float(np.mean(cov_out_list))
        horizons_report[f"+{int(hor)}h"] = {
            "horizon_hr": float(hor),
            "n_eval": int(e_in_arr.size),
            "rmse_in_K": float(np.sqrt(np.mean(e_in_arr ** 2))),
            "rmse_out_K": float(np.sqrt(np.mean(e_out_arr ** 2))),
            "mae_in_K": float(np.mean(np.abs(e_in_arr))),
            "mae_out_K": float(np.mean(np.abs(e_out_arr))),
            "coverage_in": c_in,
            "coverage_out": c_out,
            "coverage_combined": 0.5 * (c_in + c_out),
            "coverage_in_pct": 100.0 * c_in,
            "coverage_out_pct": 100.0 * c_out,
            "coverage_combined_pct": 50.0 * (c_in + c_out),
        }

    return {
        "target_start_hr": float(target_start_hr),
        "confidence": float(confidence),
        "refit_causal": bool(refit_causal),
        "params": used_params.to_dict(),
        "horizons": horizons_report,
    }


__all__ = [
    "CELSIUS_TO_KELVIN",
    "DEFAULT_INLET_HARM",
    "DEFAULT_OUTLET_HARM",
    "VALID_THERMAL_MODES",
    "BoundedThermalCallable",
    "ClampedSplineCallable",
    "KalmanThermalForecast",
    "KalmanThermalForecaster",
    "TwoScaleThermalConfig",
    "TwoScaleThermalModel",
    "TwoScaleThermalParams",
    "TwoScaleThermalTrajectory",
    "build_synoptic_boundary_callables",
    "compute_buried_damping_weights",
    "compute_spatial_temperature_profile",
    "evaluate_kalman_oos",
    "evaluate_thermal_ensemble_stats",
    "extract_synoptic_series",
    "generate_twoscale_thermal_profile",
    "load_scada_thermal_dataframe",
]

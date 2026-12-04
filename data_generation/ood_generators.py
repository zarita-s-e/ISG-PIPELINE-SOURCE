"""
SPEC-DG-V4.1 Section 5.2: Three Permanently Frozen Out-of-Distribution (OOD)
Pack Generators:

  1. `ood_v4_0_amplitude`: Extrapolative boundary stress (low-suction [38, 44] bar
     across 40 barg trip region and high-throughput up to 145 kg/s).
  2. `ood_v4_0_corner_mhe`: 8 hypercube corners of (alpha_eps, k_c, eps_drift)
     paired with 48 h steady prefix + sharp multi-step excitation.
  3. `ood_v4_0_functional_zeroshot`: 50% Matern-5/2 GRF (ell_t in [3h, 18h]) +
     50% Schroeder crest-minimized multi-sine (K_harm=16, log-spaced f_k in
     [1/72, 1/3] h^-1, phi_k = -pi*k*(k-1)/K_harm) using the exact coupled
     throughput + bounded-inventory construction with 2 h C^1 sin^2 onset taper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

from .sampling import (
    DEFAULT_N_NODES,
    DEFAULT_T_IN_NOMINAL_K,
    DEFAULT_T_OUT_NOMINAL_K,
    OmegaBounds,
    ScenarioSpec,
    SteadyFeasibilitySolver,
    classify_thermal_regime,
    derive_scenario_seed,
    get_steady_feasibility_solver,
    load_v4_1_config,
    spawn_rng_streams,
)

SECONDS_PER_HOUR: float = 3600.0

OOD_PACK_AMPLITUDE: str = "ood_v4_0_amplitude"
OOD_PACK_CORNER_MHE: str = "ood_v4_0_corner_mhe"
OOD_PACK_FUNCTIONAL: str = "ood_v4_0_functional_zeroshot"

ALL_OOD_PACK_NAMES: Tuple[str, ...] = (
    OOD_PACK_AMPLITUDE,
    OOD_PACK_CORNER_MHE,
    OOD_PACK_FUNCTIONAL,
)


# ---------------------------------------------------------------------------
# Taper Helpers for Coupled Bounded-Inventory Functional OOD (§5.2.3)
# ---------------------------------------------------------------------------


def _eval_tapers_and_derivs(
    t_s: Union[float, np.ndarray],
    t_onset_s: float = 48.0 * SECONDS_PER_HOUR,
    t_taper_s: float = 2.0 * SECONDS_PER_HOUR,
) -> Tuple[
    Union[float, np.ndarray],
    Union[float, np.ndarray],
    Union[float, np.ndarray],
    Union[float, np.ndarray],
    Union[float, np.ndarray],
]:
    """
    Evaluate the exact 2 h C^1 sin^2 onset taper `w(t_h)` and its C^2 companion
    `w2(t_h) = w(t_h) * [w(t_h) * (3 - 2*w(t_h))]` along with time derivatives
    `w'(t)`, `w2'(t)`, and `w2''(t)` [1/s, 1/s^2].

    Properties:
    - For t <= t_onset_s: w = w' = w2 = w2' = w2'' = 0 identically.
    - For t >= t_onset_s + t_taper_s: w = w2 = 1, w' = w2' = w2'' = 0 identically.
    - At t = t_onset_s (48 h): w(48) = w'(48) = 0 AND w2(48) = w2'(48) = w2''(48) = 0,
      guaranteeing m'_in(48 h) == m'_out(48 h) == 0 identically for ANY smooth
      underlying throughput and inventory waveforms.
    """
    is_scalar = np.ndim(t_s) == 0
    if is_scalar:
        tf = float(t_s)
        if tf <= t_onset_s:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        if tf >= t_onset_s + t_taper_s:
            return 1.0, 0.0, 1.0, 0.0, 0.0
        u = (tf - t_onset_s) / t_taper_s
        s = float(np.sin(0.5 * np.pi * u))
        w = s * s
        dw = (0.5 * np.pi / t_taper_s) * float(np.sin(np.pi * u))
        d2w = (0.5 * np.pi * np.pi / (t_taper_s * t_taper_s)) * float(np.cos(np.pi * u))
        w2 = w * w * (3.0 - 2.0 * w)
        dw2 = 6.0 * w * (1.0 - w) * dw
        d2w2 = 6.0 * (1.0 - 2.0 * w) * (dw * dw) + 6.0 * w * (1.0 - w) * d2w
        return w, dw, w2, dw2, d2w2

    t_arr = np.asarray(t_s, dtype=np.float64)
    w = np.zeros_like(t_arr)
    dw = np.zeros_like(t_arr)
    w2 = np.zeros_like(t_arr)
    dw2 = np.zeros_like(t_arr)
    d2w2 = np.zeros_like(t_arr)

    post = t_arr >= (t_onset_s + t_taper_s)
    w[post] = 1.0
    w2[post] = 1.0

    mid = (t_arr > t_onset_s) & (t_arr < (t_onset_s + t_taper_s))
    if np.any(mid):
        u = (t_arr[mid] - t_onset_s) / t_taper_s
        s = np.sin(0.5 * np.pi * u)
        wm = s * s
        dwm = (0.5 * np.pi / t_taper_s) * np.sin(np.pi * u)
        d2wm = (0.5 * np.pi * np.pi / (t_taper_s * t_taper_s)) * np.cos(np.pi * u)
        w[mid] = wm
        dw[mid] = dwm
        w2[mid] = wm * wm * (3.0 - 2.0 * wm)
        dw2[mid] = 6.0 * wm * (1.0 - wm) * dwm
        d2w2[mid] = 6.0 * (1.0 - 2.0 * wm) * (dwm * dwm) + 6.0 * wm * (1.0 - wm) * d2wm

    return w, dw, w2, dw2, d2w2


def _matern52_covariance_matrix(t_hours: np.ndarray, ell_t_h: float) -> np.ndarray:
    """Exact Matern-5/2 covariance kernel K(t, t') with lengthscale `ell_t_h` [h]."""
    diff = np.abs(t_hours[:, None] - t_hours[None, :])
    r = np.sqrt(5.0) * diff / float(ell_t_h)
    cov = (1.0 + r + (r * r) / 3.0) * np.exp(-r)
    cov[np.diag_indices_from(cov)] += 1.0e-10
    return cov


# ---------------------------------------------------------------------------
# Picklable Coupled Throughput + Bounded-Inventory Functional Waveform
# ---------------------------------------------------------------------------


class CoupledWaveformCallable:
    """
    Picklable continuous flow waveform implementing SPEC-DG-V4.1 §5.2.3:
        m_in(t)  = m_ss + w(t_h) * dm_thru(t) + 0.5 * d_zeta_pack(t)
        m_out(t) = m_ss + w(t_h) * dm_thru(t) - 0.5 * d_zeta_pack(t)
    where `zeta_pack(t) = w(t_h) * zeta_0(t)` has exact antiderivative property:
        int_{48h}^{t} (m_in(xi) - m_out(xi)) dxi == zeta_pack(t)
    and exact C^1 onset `m'_in(48h) == m'_out(48h) == 0`.

    Supports both `waveform_kind == "matern52_grf"` (C^2 CubicSpline basis) and
    `waveform_kind == "schroeder_multisine"` (exact analytic 16-harmonic cosine sum).
    """

    def __init__(
        self,
        *,
        waveform_kind: str,
        m_ss_kg_s: float,
        m_steady_kg: float,
        t_onset_h: float = 48.0,
        t_taper_h: float = 2.0,
        t_end_h: float = 240.0,
        # GRF spline arrays (when waveform_kind == "matern52_grf")
        t_knots_s: Optional[np.ndarray] = None,
        thru_knots: Optional[np.ndarray] = None,
        zeta_knots: Optional[np.ndarray] = None,
        ell_t_thru_h: Optional[float] = None,
        ell_t_zeta_h: Optional[float] = None,
        # Schroeder harmonic parameters (when waveform_kind == "schroeder_multisine")
        freqs_inv_h: Optional[np.ndarray] = None,
        schroeder_phases: Optional[np.ndarray] = None,
        thru_amps: Optional[np.ndarray] = None,
        zeta_amps: Optional[np.ndarray] = None,
        thru_phase_shift: float = 0.0,
        zeta_phase_shift: float = 0.0,
    ) -> None:
        if waveform_kind not in ("matern52_grf", "schroeder_multisine"):
            raise ValueError(f"Unsupported waveform_kind={waveform_kind!r}")
        self.waveform_kind = str(waveform_kind)
        self.m_ss_kg_s = float(m_ss_kg_s)
        self.m_steady_kg = float(m_steady_kg)
        self.t_onset_h = float(t_onset_h)
        self.t_taper_h = float(t_taper_h)
        self.t_end_h = float(t_end_h)
        self.t_onset_s = self.t_onset_h * SECONDS_PER_HOUR
        self.t_taper_s = self.t_taper_h * SECONDS_PER_HOUR
        self.t_end_s = self.t_end_h * SECONDS_PER_HOUR

        self.breakpoints_s: Tuple[float, ...] = (
            self.t_onset_s,
            self.t_onset_s + self.t_taper_s,
        )

        self.ell_t_thru_h = float(ell_t_thru_h) if ell_t_thru_h is not None else None
        self.ell_t_zeta_h = float(ell_t_zeta_h) if ell_t_zeta_h is not None else None

        if self.waveform_kind == "matern52_grf":
            assert t_knots_s is not None and thru_knots is not None and zeta_knots is not None
            self.t_knots_s = np.ascontiguousarray(t_knots_s, dtype=np.float64)
            self.thru_knots = np.ascontiguousarray(thru_knots, dtype=np.float64)
            self.zeta_knots = np.ascontiguousarray(zeta_knots, dtype=np.float64)
            self._build_splines()
            self.freqs_inv_h = None
            self.schroeder_phases = None
            self.thru_amps = None
            self.zeta_amps = None
            self.thru_phase_shift = 0.0
            self.zeta_phase_shift = 0.0
        else:
            assert (
                freqs_inv_h is not None
                and schroeder_phases is not None
                and thru_amps is not None
                and zeta_amps is not None
            )
            self.t_knots_s = None
            self.thru_knots = None
            self.zeta_knots = None
            self._sp_thru = None
            self._sp_thru_d1 = None
            self._sp_zeta = None
            self._sp_zeta_d1 = None
            self._sp_zeta_d2 = None
            self.freqs_inv_h = np.ascontiguousarray(freqs_inv_h, dtype=np.float64)
            self.omega_rad_s = 2.0 * np.pi * self.freqs_inv_h / SECONDS_PER_HOUR
            self.schroeder_phases = np.ascontiguousarray(schroeder_phases, dtype=np.float64)
            self.thru_amps = np.ascontiguousarray(thru_amps, dtype=np.float64)
            self.zeta_amps = np.ascontiguousarray(zeta_amps, dtype=np.float64)
            self.thru_phase_shift = float(thru_phase_shift)
            self.zeta_phase_shift = float(zeta_phase_shift)

    def _build_splines(self) -> None:
        self._sp_thru = CubicSpline(
            self.t_knots_s, self.thru_knots, bc_type="natural", extrapolate=True
        )
        self._sp_thru_d1 = self._sp_thru.derivative(1)
        self._sp_zeta = CubicSpline(
            self.t_knots_s, self.zeta_knots, bc_type="natural", extrapolate=True
        )
        self._sp_zeta_d1 = self._sp_zeta.derivative(1)
        self._sp_zeta_d2 = self._sp_zeta.derivative(2)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Drop CubicSpline objects for compact, deterministic pickling and rebuild on unpickle
        for k in ("_sp_thru", "_sp_thru_d1", "_sp_zeta", "_sp_zeta_d1", "_sp_zeta_d2"):
            state[k] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.waveform_kind == "matern52_grf":
            self._build_splines()

    def _eval_raw_components(
        self, t_s: Union[float, np.ndarray]
    ) -> Tuple[
        Union[float, np.ndarray],
        Union[float, np.ndarray],
        Union[float, np.ndarray],
        Union[float, np.ndarray],
        Union[float, np.ndarray],
    ]:
        """Return `(dm_thru, dm_thru', zeta_tilde, zeta_tilde', zeta_tilde'')`."""
        is_scalar = np.ndim(t_s) == 0
        if self.waveform_kind == "matern52_grf":
            if is_scalar:
                tc = min(max(float(t_s), self.t_onset_s), self.t_end_s)
                return (
                    float(self._sp_thru(tc)),
                    float(self._sp_thru_d1(tc)),
                    float(self._sp_zeta(tc)),
                    float(self._sp_zeta_d1(tc)),
                    float(self._sp_zeta_d2(tc)),
                )
            tc = np.clip(np.asarray(t_s, dtype=np.float64), self.t_onset_s, self.t_end_s)
            return (
                np.asarray(self._sp_thru(tc), dtype=np.float64),
                np.asarray(self._sp_thru_d1(tc), dtype=np.float64),
                np.asarray(self._sp_zeta(tc), dtype=np.float64),
                np.asarray(self._sp_zeta_d1(tc), dtype=np.float64),
                np.asarray(self._sp_zeta_d2(tc), dtype=np.float64),
            )

        # Exact analytic Schroeder multi-sine sum
        omega = self.omega_rad_s
        if is_scalar:
            dt = max(0.0, min(float(t_s), self.t_end_s) - self.t_onset_s)
            arg_th = omega * dt + self.schroeder_phases + self.thru_phase_shift
            arg_ze = omega * dt + self.schroeder_phases + self.zeta_phase_shift
            c_th = np.cos(arg_th)
            s_th = np.sin(arg_th)
            c_ze = np.cos(arg_ze)
            s_ze = np.sin(arg_ze)
            dm = float(np.dot(self.thru_amps, c_th))
            ddm = float(-np.dot(self.thru_amps * omega, s_th))
            z = float(np.dot(self.zeta_amps, c_ze))
            dz = float(-np.dot(self.zeta_amps * omega, s_ze))
            d2z = float(-np.dot(self.zeta_amps * (omega * omega), c_ze))
            return dm, ddm, z, dz, d2z

        dt_arr = np.clip(np.asarray(t_s, dtype=np.float64), self.t_onset_s, self.t_end_s) - self.t_onset_s
        arg_th = dt_arr[:, None] * omega[None, :] + (self.schroeder_phases + self.thru_phase_shift)[None, :]
        arg_ze = dt_arr[:, None] * omega[None, :] + (self.schroeder_phases + self.zeta_phase_shift)[None, :]
        c_th = np.cos(arg_th)
        s_th = np.sin(arg_th)
        c_ze = np.cos(arg_ze)
        s_ze = np.sin(arg_ze)
        dm = c_th @ self.thru_amps
        ddm = -(s_th @ (self.thru_amps * omega))
        z = c_ze @ self.zeta_amps
        dz = -(s_ze @ (self.zeta_amps * omega))
        d2z = -(c_ze @ (self.zeta_amps * (omega * omega)))
        return dm, ddm, z, dz, d2z

    def zeta_pack(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Cumulative bounded inventory perturbation zeta_pack(t) [kg]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return 0.0
        _, _, w2, _, _ = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        _, _, z, _, _ = self._eval_raw_components(t_s)
        val = w2 * z
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def d_zeta_pack_dt(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Instantaneous inventory packing rate d_zeta_pack/dt = m_in - m_out [kg/s]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return 0.0
        _, _, w2, dw2, _ = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        _, _, z, dz, _ = self._eval_raw_components(t_s)
        val = dw2 * z + w2 * dz
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def dm_thru_tapered(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Tapered common-mode throughput perturbation w(t_h) * dm_thru(t) [kg/s]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return 0.0
        w, _, _, _, _ = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        dm, _, _, _, _ = self._eval_raw_components(t_s)
        val = w * dm
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def m_in(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Continuous KBA inlet mass flow boundary callable m_in(t) [kg/s]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return self.m_ss_kg_s
        w, _, w2, dw2, _ = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        dm, _, z, dz, _ = self._eval_raw_components(t_s)
        val = self.m_ss_kg_s + w * dm + 0.5 * (dw2 * z + w2 * dz)
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def m_out(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Continuous HRM outlet mass flow boundary callable m_out(t) [kg/s]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return self.m_ss_kg_s
        w, _, w2, dw2, _ = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        dm, _, z, dz, _ = self._eval_raw_components(t_s)
        val = self.m_ss_kg_s + w * dm - 0.5 * (dw2 * z + w2 * dz)
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def dm_in_dt(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Exact analytical first derivative m'_in(t) [kg/s^2]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return 0.0
        w, dw, w2, dw2, d2w2 = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        dm, ddm, z, dz, d2z = self._eval_raw_components(t_s)
        d_thru = dw * dm + w * ddm
        d2_zeta = d2w2 * z + 2.0 * dw2 * dz + w2 * d2z
        val = d_thru + 0.5 * d2_zeta
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)

    def dm_out_dt(self, t_s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Exact analytical first derivative m'_out(t) [kg/s^2]."""
        is_scalar = np.ndim(t_s) == 0
        if is_scalar and float(t_s) <= self.t_onset_s:
            return 0.0
        w, dw, w2, dw2, d2w2 = _eval_tapers_and_derivs(t_s, self.t_onset_s, self.t_taper_s)
        dm, ddm, z, dz, d2z = self._eval_raw_components(t_s)
        d_thru = dw * dm + w * ddm
        d2_zeta = d2w2 * z + 2.0 * dw2 * dz + w2 * d2z
        val = d_thru - 0.5 * d2_zeta
        return float(val) if is_scalar else np.asarray(val, dtype=np.float64)


def _scale_coupled_waveform_components(
    *,
    t_eval_s: np.ndarray,
    w: np.ndarray,
    dw: np.ndarray,
    w2: np.ndarray,
    dw2: np.ndarray,
    d2w2: np.ndarray,
    dm_raw: np.ndarray,
    ddm_raw: np.ndarray,
    z_raw: np.ndarray,
    dz_raw: np.ndarray,
    d2z_raw: np.ndarray,
    m_ss_kg_s: float,
    m_steady_kg: float,
    target_thru_frac: float,
    target_pack_frac: float,
    max_thru_frac: float = 0.245,
    max_pack_frac: float = 0.058,
    max_d_zeta_kg_s: float = 24.0,
    max_slew_kg_s2: float = 1.85,
    flow_floor_kg_s: float = 15.0,
    flow_ceil_kg_s: float = 185.0,
) -> Tuple[float, float]:
    """
    Compute strict positive scale factors `(s_thru, s_zeta)` guaranteeing:
      - |w * dm_thru| <= max_thru_frac * m_ss <= 0.25 * m_ss
      - |zeta_pack| <= max_pack_frac * M_steady <= 0.06 * M_steady
      - |d_zeta_pack/dt| <= max_d_zeta_kg_s <= 25.0 kg/s
      - |m'_in|, |m'_out| <= max_slew_kg_s2 <= 2.0 kg/s^2
      - flow_floor_kg_s <= m_in, m_out <= flow_ceil_kg_s
    """
    tapered_dm = w * dm_raw
    d_tapered_dm = dw * dm_raw + w * ddm_raw
    zeta = w2 * z_raw
    d_zeta = dw2 * z_raw + w2 * dz_raw
    d2_zeta = d2w2 * z_raw + 2.0 * dw2 * dz_raw + w2 * d2z_raw

    peak_dm = max(float(np.max(np.abs(tapered_dm))), 1.0e-12)
    peak_d_dm = max(float(np.max(np.abs(d_tapered_dm))), 1.0e-12)
    peak_zeta = max(float(np.max(np.abs(zeta))), 1.0e-12)
    peak_d_zeta = max(float(np.max(np.abs(d_zeta))), 1.0e-12)
    peak_d2_zeta = max(float(np.max(np.abs(d2_zeta))), 1.0e-12)

    # Initial target scales within hard limits
    thru_cap = min(target_thru_frac, max_thru_frac) * m_ss_kg_s
    s_thru = min(
        thru_cap / peak_dm,
        (0.5 * max_slew_kg_s2) / peak_d_dm,
    )

    pack_cap = min(target_pack_frac, max_pack_frac) * m_steady_kg
    s_zeta = min(
        pack_cap / peak_zeta,
        max_d_zeta_kg_s / peak_d_zeta,
        max_slew_kg_s2 / peak_d2_zeta,
    )

    # Joint flow envelope check: m_ss +/- (|w*dm| + 0.5*|d_zeta|)
    margin_low = max(1.0, m_ss_kg_s - flow_floor_kg_s)
    margin_high = max(1.0, flow_ceil_kg_s - m_ss_kg_s)
    flow_margin = min(margin_low, margin_high)

    max_dev = float(
        np.max(np.abs(s_thru * tapered_dm) + 0.5 * np.abs(s_zeta * d_zeta))
    )
    if max_dev > flow_margin:
        shrink = (0.98 * flow_margin) / max_dev
        s_thru *= shrink
        s_zeta *= shrink

    # Final combined slew check
    max_slew = float(
        np.max(np.abs(s_thru * d_tapered_dm) + 0.5 * np.abs(s_zeta * d2_zeta))
    )
    if max_slew > max_slew_kg_s2:
        shrink = (0.98 * max_slew_kg_s2) / max_slew
        s_thru *= shrink
        s_zeta *= shrink

    return float(s_thru), float(s_zeta)


def build_matern52_grf_waveform(
    *,
    rng: np.random.Generator,
    m_ss_kg_s: float,
    m_steady_kg: float,
    ell_t_bounds_h: Tuple[float, float] = (3.0, 18.0),
    t_onset_h: float = 48.0,
    t_taper_h: float = 2.0,
    t_end_h: float = 240.0,
    dt_knot_h: float = 0.5,
) -> CoupledWaveformCallable:
    """Build a bounded-inventory C^1-tapered Matern-5/2 GRF waveform."""
    ell_thru = float(rng.uniform(ell_t_bounds_h[0], ell_t_bounds_h[1]))
    ell_zeta = float(rng.uniform(ell_t_bounds_h[0], ell_t_bounds_h[1]))

    n_knots = int(round((t_end_h - t_onset_h) / dt_knot_h)) + 1
    t_knots_h = np.linspace(t_onset_h, t_end_h, n_knots, dtype=np.float64)
    t_knots_s = t_knots_h * SECONDS_PER_HOUR

    L_thru = np.linalg.cholesky(_matern52_covariance_matrix(t_knots_h, ell_thru))
    L_zeta = np.linalg.cholesky(_matern52_covariance_matrix(t_knots_h, ell_zeta))

    dm_knots = L_thru @ rng.standard_normal(n_knots)
    dm_knots = dm_knots - float(np.mean(dm_knots))
    z_knots = L_zeta @ rng.standard_normal(n_knots)
    z_knots = z_knots - float(np.mean(z_knots))

    sp_dm = CubicSpline(t_knots_s, dm_knots, bc_type="natural", extrapolate=True)
    sp_z = CubicSpline(t_knots_s, z_knots, bc_type="natural", extrapolate=True)

    # Dense evaluation grid covering both onset taper (60s) and full horizon (300s)
    t_taper_grid = np.linspace(
        t_onset_h * SECONDS_PER_HOUR,
        (t_onset_h + t_taper_h) * SECONDS_PER_HOUR,
        121,
        dtype=np.float64,
    )
    t_body_grid = np.linspace(
        (t_onset_h + t_taper_h) * SECONDS_PER_HOUR,
        t_end_h * SECONDS_PER_HOUR,
        2281,
        dtype=np.float64,
    )
    t_eval_s = np.unique(np.concatenate([t_taper_grid, t_body_grid]))

    w, dw, w2, dw2, d2w2 = _eval_tapers_and_derivs(
        t_eval_s, t_onset_h * SECONDS_PER_HOUR, t_taper_h * SECONDS_PER_HOUR
    )

    target_thru_frac = float(rng.uniform(0.14, 0.24))
    target_pack_frac = float(rng.uniform(0.030, 0.056))

    s_thru, s_zeta = _scale_coupled_waveform_components(
        t_eval_s=t_eval_s,
        w=w,
        dw=dw,
        w2=w2,
        dw2=dw2,
        d2w2=d2w2,
        dm_raw=np.asarray(sp_dm(t_eval_s), dtype=np.float64),
        ddm_raw=np.asarray(sp_dm.derivative(1)(t_eval_s), dtype=np.float64),
        z_raw=np.asarray(sp_z(t_eval_s), dtype=np.float64),
        dz_raw=np.asarray(sp_z.derivative(1)(t_eval_s), dtype=np.float64),
        d2z_raw=np.asarray(sp_z.derivative(2)(t_eval_s), dtype=np.float64),
        m_ss_kg_s=m_ss_kg_s,
        m_steady_kg=m_steady_kg,
        target_thru_frac=target_thru_frac,
        target_pack_frac=target_pack_frac,
    )

    return CoupledWaveformCallable(
        waveform_kind="matern52_grf",
        m_ss_kg_s=m_ss_kg_s,
        m_steady_kg=m_steady_kg,
        t_onset_h=t_onset_h,
        t_taper_h=t_taper_h,
        t_end_h=t_end_h,
        t_knots_s=t_knots_s,
        thru_knots=dm_knots * s_thru,
        zeta_knots=z_knots * s_zeta,
        ell_t_thru_h=ell_thru,
        ell_t_zeta_h=ell_zeta,
    )


def build_schroeder_multisine_waveform(
    *,
    rng: np.random.Generator,
    m_ss_kg_s: float,
    m_steady_kg: float,
    k_harm: int = 16,
    f_min_inv_h: float = 1.0 / 72.0,
    f_max_inv_h: float = 1.0 / 3.0,
    t_onset_h: float = 48.0,
    t_taper_h: float = 2.0,
    t_end_h: float = 240.0,
) -> CoupledWaveformCallable:
    """
    Build a bounded-inventory C^1-tapered Schroeder crest-minimized multi-sine waveform:
      - K_harm = 16 log-spaced frequencies f_k in [1/72, 1/3] h^-1
      - Exact Schroeder phases phi_k = -pi * k * (k - 1) / K_harm (k = 1..K_harm)
    """
    k_idx = np.arange(1, int(k_harm) + 1, dtype=np.float64)
    freqs_inv_h = np.geomspace(float(f_min_inv_h), float(f_max_inv_h), int(k_harm))
    schroeder_phases = -np.pi * k_idx * (k_idx - 1.0) / float(k_harm)

    # Mild positive spectral weights + independent global phase shifts (preserve crest factor)
    thru_weights = rng.uniform(0.65, 1.35, size=int(k_harm))
    # Weight inventory harmonics slightly toward lower frequencies so |zeta| stays rich without saturating d_zeta/dt
    zeta_weights = rng.uniform(0.65, 1.35, size=int(k_harm)) * (
        (freqs_inv_h[0] / freqs_inv_h) ** 0.35
    )
    thru_shift = float(rng.uniform(0.0, 2.0 * np.pi))
    zeta_shift = float(rng.uniform(0.0, 2.0 * np.pi))

    t_onset_s = t_onset_h * SECONDS_PER_HOUR
    t_taper_s = t_taper_h * SECONDS_PER_HOUR
    t_end_s = t_end_h * SECONDS_PER_HOUR

    t_taper_grid = np.linspace(t_onset_s, t_onset_s + t_taper_s, 121, dtype=np.float64)
    t_body_grid = np.linspace(t_onset_s + t_taper_s, t_end_s, 2281, dtype=np.float64)
    t_eval_s = np.unique(np.concatenate([t_taper_grid, t_body_grid]))

    omega = 2.0 * np.pi * freqs_inv_h / SECONDS_PER_HOUR
    dt_arr = t_eval_s - t_onset_s
    arg_th = dt_arr[:, None] * omega[None, :] + (schroeder_phases + thru_shift)[None, :]
    arg_ze = dt_arr[:, None] * omega[None, :] + (schroeder_phases + zeta_shift)[None, :]

    dm_raw = np.cos(arg_th) @ thru_weights
    ddm_raw = -(np.sin(arg_th) @ (thru_weights * omega))
    z_raw = np.cos(arg_ze) @ zeta_weights
    dz_raw = -(np.sin(arg_ze) @ (zeta_weights * omega))
    d2z_raw = -(np.cos(arg_ze) @ (zeta_weights * (omega * omega)))

    w, dw, w2, dw2, d2w2 = _eval_tapers_and_derivs(t_eval_s, t_onset_s, t_taper_s)

    target_thru_frac = float(rng.uniform(0.14, 0.24))
    target_pack_frac = float(rng.uniform(0.030, 0.056))

    s_thru, s_zeta = _scale_coupled_waveform_components(
        t_eval_s=t_eval_s,
        w=w,
        dw=dw,
        w2=w2,
        dw2=dw2,
        d2w2=d2w2,
        dm_raw=dm_raw,
        ddm_raw=ddm_raw,
        z_raw=z_raw,
        dz_raw=dz_raw,
        d2z_raw=d2z_raw,
        m_ss_kg_s=m_ss_kg_s,
        m_steady_kg=m_steady_kg,
        target_thru_frac=target_thru_frac,
        target_pack_frac=target_pack_frac,
    )

    return CoupledWaveformCallable(
        waveform_kind="schroeder_multisine",
        m_ss_kg_s=m_ss_kg_s,
        m_steady_kg=m_steady_kg,
        t_onset_h=t_onset_h,
        t_taper_h=t_taper_h,
        t_end_h=t_end_h,
        freqs_inv_h=freqs_inv_h,
        schroeder_phases=schroeder_phases,
        thru_amps=thru_weights * s_thru,
        zeta_amps=zeta_weights * s_zeta,
        thru_phase_shift=thru_shift,
        zeta_phase_shift=zeta_shift,
    )


# ---------------------------------------------------------------------------
# Pack 1: ood_v4_0_amplitude (§5.2.1)
# ---------------------------------------------------------------------------


def generate_ood_amplitude_pack(
    n_scenarios: int = 30,
    *,
    master_seed: int = 20261204,
    pack_name: str = OOD_PACK_AMPLITUDE,
    total_duration_h: float = 240.0,
    steady_prefix_h: float = 48.0,
    base_cadence_s: int = 900,
    n_nodes: int = DEFAULT_N_NODES,
    thermal_mode: str = "pchip_instant",
    capacitance_policy: str = "inlet",
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> List[ScenarioSpec]:
    """
    Generate `ood_v4_0_amplitude`: extrapolative boundary stress pushing station
    pressures and flows 5-10% beyond main-pool bounds, split evenly between:
      - low-suction trajectories dipping into [38.0, 44.0] bar across 40 barg trip
      - high-throughput / high-pressure regimes up to 145.0 kg/s within [10, 100] bar
    """
    feas = solver if solver is not None else get_steady_feasibility_solver(n_nodes=n_nodes)
    n_low = int(n_scenarios) // 2
    specs: List[ScenarioSpec] = []

    for idx in range(int(n_scenarios)):
        seed_int, seed_hex = derive_scenario_seed(master_seed, pack_name, idx)
        rng_phys, _, _ = spawn_rng_streams(seed_int)

        is_low_suction = idx < n_low
        alpha_eps = float(rng_phys.uniform(0.75, 1.35))
        k_c = float(rng_phys.uniform(0.85, 1.10))
        eps_drift = float(rng_phys.uniform(-1.50, 3.00))
        dT_season_K = float(rng_phys.uniform(-8.0, 8.0))
        alpha_T_diurnal = float(rng_phys.uniform(0.75, 1.25))
        T_in_base_K = DEFAULT_T_IN_NOMINAL_K + dT_season_K
        T_out_base_K = DEFAULT_T_OUT_NOMINAL_K + dT_season_K

        if is_low_suction:
            # 5-10% below main-pool lower P_anchor bound (48.0 bar) -> [43.5, 47.0] bar
            p_anchor_bar = float(rng_phys.uniform(43.5, 47.0))
            m_upper = feas.compute_m_max(
                p_anchor_bar=p_anchor_bar,
                alpha_eps=alpha_eps,
                T_in_K=T_in_base_K,
                T_out_K=T_out_base_K,
                m_min_kg_s=45.0,
                m_cap_kg_s=95.0,
                p_out_floor_bar=38.5,
            )
            m_ss_kg_s = float(rng_phys.uniform(45.0, max(46.0, min(85.0, m_upper))))
            subregime = "low_suction_trip"
            event_params: Dict[str, Any] = {
                "amplitude_subregime": subregime,
                "target_outlet_dip_bar": float(rng_phys.uniform(38.0, 42.5)),
                "inlet_drop_frac": float(rng_phys.uniform(0.14, 0.24)),
                "outlet_surge_frac": float(rng_phys.uniform(0.05, 0.12)),
                "ramp_h": float(rng_phys.uniform(1.5, 6.0)),
                "hold_h": float(rng_phys.uniform(8.0, 24.0)),
                "recovery_ramp_h": float(rng_phys.uniform(3.0, 10.0)),
            }
        else:
            # 5-10% above main-pool upper P_anchor (72.0 bar) & high-throughput up to 145 kg/s
            p_anchor_bar = float(rng_phys.uniform(73.5, 79.0))
            m_upper = feas.compute_m_max(
                p_anchor_bar=p_anchor_bar,
                alpha_eps=alpha_eps,
                T_in_K=T_in_base_K,
                T_out_K=T_out_base_K,
                m_min_kg_s=115.0,
                m_cap_kg_s=145.0,
                p_out_floor_bar=42.0,
            )
            m_lo = min(132.0, max(115.0, m_upper - 10.0))
            m_ss_kg_s = float(rng_phys.uniform(m_lo, max(m_lo + 0.5, m_upper)))
            subregime = "high_throughput_pressure"
            event_params = {
                "amplitude_subregime": subregime,
                "peak_flow_kg_s": float(min(148.0, max(m_ss_kg_s + 5.0, rng_phys.uniform(138.0, 145.0)))),
                "inlet_surge_frac": float(rng_phys.uniform(0.04, 0.10)),
                "outlet_drop_frac": float(rng_phys.uniform(0.05, 0.12)),
                "ramp_h": float(rng_phys.uniform(1.0, 6.0)),
                "hold_h": float(rng_phys.uniform(8.0, 24.0)),
                "recovery_ramp_h": float(rng_phys.uniform(2.0, 8.0)),
            }

        p_prof_Pa = feas.march_steady_profile_Pa(
            p_anchor_bar, m_ss_kg_s, alpha_eps, T_in_base_K, T_out_base_K
        )
        p_out_steady_bar = float(p_prof_Pa[-1] * 1.0e-5)
        m_steady_est_kg = feas.compute_steady_linepack_kg(
            p_prof_Pa, T_in_base_K, T_out_base_K, k_c=k_c
        )
        thermal_regime = classify_thermal_regime(dT_season_K)
        is_steady_prefix = (idx % 2 == 0)

        specs.append(
            ScenarioSpec(
                scenario_id=f"{pack_name}__s{idx:04d}",
                campaign_id=pack_name,
                sobol_idx=idx,
                seed_hex=seed_hex,
                seed_int=seed_int,
                alpha_eps=alpha_eps,
                k_c=k_c,
                lhs_eps_drift_prior_kg_s=eps_drift,
                p_anchor_bar=p_anchor_bar,
                m_ss_kg_s=m_ss_kg_s,
                dT_season_K=dT_season_K,
                alpha_T_diurnal=alpha_T_diurnal,
                m_max_feasible_kg_s=float(m_upper),
                p_out_steady_bar=p_out_steady_bar,
                m_steady_est_kg=m_steady_est_kg,
                T_in_base_K=T_in_base_K,
                T_out_base_K=T_out_base_K,
                event_family="ood_amplitude",
                history_pattern=subregime,
                thermal_regime=thermal_regime,
                stratum_key=f"ood_amplitude__{subregime}__{thermal_regime}",
                is_steady_prefix=is_steady_prefix,
                split=pack_name,
                total_duration_h=float(total_duration_h),
                steady_prefix_h=float(steady_prefix_h),
                base_cadence_s=int(base_cadence_s),
                n_nodes=int(n_nodes),
                thermal_mode=str(thermal_mode),
                capacitance_policy=str(capacitance_policy),
                is_ood=True,
                ood_pack_name=pack_name,
                event_params=event_params,
                custom_flow_waveform=None,
            )
        )

    return specs


# ---------------------------------------------------------------------------
# Pack 2: ood_v4_0_corner_mhe (§5.2.2)
# ---------------------------------------------------------------------------


def generate_ood_corner_mhe_pack(
    n_scenarios: int = 30,
    *,
    master_seed: int = 20261204,
    pack_name: str = OOD_PACK_CORNER_MHE,
    total_duration_h: float = 240.0,
    steady_prefix_h: float = 48.0,
    base_cadence_s: int = 900,
    n_nodes: int = DEFAULT_N_NODES,
    thermal_mode: str = "pchip_instant",
    capacitance_policy: str = "inlet",
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> List[ScenarioSpec]:
    """
    Generate `ood_v4_0_corner_mhe`: samples (alpha_eps, k_c, eps_drift) near all
    2^3 = 8 extreme Omega corners paired with a strict 48 h steady prefix +
    sharp multi-step excitation for online L-BFGS MHE benchmarking.
    """
    feas = solver if solver is not None else get_steady_feasibility_solver(n_nodes=n_nodes)
    alpha_corners = ((0.60, 0.65), (1.55, 1.60))
    kc_corners = ((0.80, 0.82), (1.13, 1.15))
    drift_corners = ((-1.50, -1.35), (2.80, 3.00))

    specs: List[ScenarioSpec] = []
    for idx in range(int(n_scenarios)):
        seed_int, seed_hex = derive_scenario_seed(master_seed, pack_name, idx)
        rng_phys, _, _ = spawn_rng_streams(seed_int)

        corner_idx = idx % 8
        b_alpha = (corner_idx >> 0) & 1
        b_kc = (corner_idx >> 1) & 1
        b_drift = (corner_idx >> 2) & 1

        alpha_eps = float(rng_phys.uniform(*alpha_corners[b_alpha]))
        k_c = float(rng_phys.uniform(*kc_corners[b_kc]))
        eps_drift = float(rng_phys.uniform(*drift_corners[b_drift]))
        dT_season_K = float(rng_phys.uniform(-6.0, 6.0))
        alpha_T_diurnal = float(rng_phys.uniform(0.80, 1.20))
        T_in_base_K = DEFAULT_T_IN_NOMINAL_K + dT_season_K
        T_out_base_K = DEFAULT_T_OUT_NOMINAL_K + dT_season_K

        p_anchor_bar = float(rng_phys.uniform(55.0, 70.0))
        m_upper = feas.compute_m_max(
            p_anchor_bar=p_anchor_bar,
            alpha_eps=alpha_eps,
            T_in_K=T_in_base_K,
            T_out_K=T_out_base_K,
            m_min_kg_s=50.0,
            m_cap_kg_s=120.0,
            p_out_floor_bar=42.0,
        )
        m_ss_kg_s = float(rng_phys.uniform(52.0, max(54.0, min(115.0, m_upper))))

        p_prof_Pa = feas.march_steady_profile_Pa(
            p_anchor_bar, m_ss_kg_s, alpha_eps, T_in_base_K, T_out_base_K
        )
        p_out_steady_bar = float(p_prof_Pa[-1] * 1.0e-5)
        m_steady_est_kg = feas.compute_steady_linepack_kg(
            p_prof_Pa, T_in_base_K, T_out_base_K, k_c=k_c
        )
        thermal_regime = classify_thermal_regime(dT_season_K)

        event_params: Dict[str, Any] = {
            "corner_idx": corner_idx,
            "corner_bits": [b_alpha, b_kc, b_drift],
            "n_steps": int(rng_phys.integers(3, 5)),
            "step_ramp_h": float(rng_phys.uniform(0.5, 1.5)),
            "step_magnitude_frac": float(rng_phys.uniform(0.12, 0.22)),
        }

        specs.append(
            ScenarioSpec(
                scenario_id=f"{pack_name}__s{idx:04d}",
                campaign_id=pack_name,
                sobol_idx=idx,
                seed_hex=seed_hex,
                seed_int=seed_int,
                alpha_eps=alpha_eps,
                k_c=k_c,
                lhs_eps_drift_prior_kg_s=eps_drift,
                p_anchor_bar=p_anchor_bar,
                m_ss_kg_s=m_ss_kg_s,
                dT_season_K=dT_season_K,
                alpha_T_diurnal=alpha_T_diurnal,
                m_max_feasible_kg_s=float(m_upper),
                p_out_steady_bar=p_out_steady_bar,
                m_steady_est_kg=m_steady_est_kg,
                T_in_base_K=T_in_base_K,
                T_out_base_K=T_out_base_K,
                event_family="ood_corner_mhe",
                history_pattern=f"corner_{corner_idx}",
                thermal_regime=thermal_regime,
                stratum_key=f"ood_corner_mhe__corner_{corner_idx}__{thermal_regime}",
                is_steady_prefix=True,  # Mandatory 48h steady prefix for MHE (§5.2.2)
                split=pack_name,
                total_duration_h=float(total_duration_h),
                steady_prefix_h=float(steady_prefix_h),
                base_cadence_s=int(base_cadence_s),
                n_nodes=int(n_nodes),
                thermal_mode=str(thermal_mode),
                capacitance_policy=str(capacitance_policy),
                is_ood=True,
                ood_pack_name=pack_name,
                event_params=event_params,
                custom_flow_waveform=None,
            )
        )

    return specs


# ---------------------------------------------------------------------------
# Pack 3: ood_v4_0_functional_zeroshot (§5.2.3)
# ---------------------------------------------------------------------------


def generate_ood_functional_zeroshot_pack(
    n_scenarios: int = 30,
    *,
    master_seed: int = 20261204,
    pack_name: str = OOD_PACK_FUNCTIONAL,
    omega_bounds: Optional[OmegaBounds] = None,
    total_duration_h: float = 240.0,
    steady_prefix_h: float = 48.0,
    base_cadence_s: int = 900,
    n_nodes: int = DEFAULT_N_NODES,
    thermal_mode: str = "pchip_instant",
    capacitance_policy: str = "inlet",
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> List[ScenarioSpec]:
    """
    Generate `ood_v4_0_functional_zeroshot`: 50% Matern-5/2 GRF (ell_t in [3, 18] h)
    + 50% Schroeder crest-minimized multi-sine (K_harm=16, f_k in [1/72, 1/3] h^-1)
    with exact coupled throughput + bounded-inventory construction and 2 h C^1
    sin^2 onset taper on (48, 240] h.
    """
    bounds = omega_bounds if omega_bounds is not None else OmegaBounds()
    feas = solver if solver is not None else get_steady_feasibility_solver(n_nodes=n_nodes)

    n_grf = int(n_scenarios) // 2
    specs: List[ScenarioSpec] = []

    for idx in range(int(n_scenarios)):
        seed_int, seed_hex = derive_scenario_seed(master_seed, pack_name, idx)
        rng_phys, _, _ = spawn_rng_streams(seed_int)

        alpha_eps = float(rng_phys.uniform(0.70, 1.45))
        k_c = float(rng_phys.uniform(bounds.k_c[0], bounds.k_c[1]))
        eps_drift = float(rng_phys.uniform(*bounds.lhs_eps_drift_prior_kg_s))
        dT_season_K = float(rng_phys.uniform(*bounds.dT_season_K))
        alpha_T_diurnal = float(rng_phys.uniform(*bounds.alpha_T_diurnal))
        T_in_base_K = DEFAULT_T_IN_NOMINAL_K + dT_season_K
        T_out_base_K = DEFAULT_T_OUT_NOMINAL_K + dT_season_K

        p_anchor_bar = float(rng_phys.uniform(54.0, 70.0))
        m_upper = feas.compute_m_max(
            p_anchor_bar=p_anchor_bar,
            alpha_eps=alpha_eps,
            T_in_K=T_in_base_K,
            T_out_K=T_out_base_K,
            m_min_kg_s=50.0,
            m_cap_kg_s=125.0,
            p_out_floor_bar=42.0,
        )
        m_ss_kg_s = float(rng_phys.uniform(55.0, max(56.0, min(118.0, m_upper))))

        p_prof_Pa = feas.march_steady_profile_Pa(
            p_anchor_bar, m_ss_kg_s, alpha_eps, T_in_base_K, T_out_base_K
        )
        p_out_steady_bar = float(p_prof_Pa[-1] * 1.0e-5)
        m_steady_est_kg = feas.compute_steady_linepack_kg(
            p_prof_Pa, T_in_base_K, T_out_base_K, k_c=k_c
        )
        thermal_regime = classify_thermal_regime(dT_season_K, bounds.dT_season_K)

        if idx < n_grf:
            wf = build_matern52_grf_waveform(
                rng=rng_phys,
                m_ss_kg_s=m_ss_kg_s,
                m_steady_kg=m_steady_est_kg,
                ell_t_bounds_h=(3.0, 18.0),
                t_onset_h=steady_prefix_h,
                t_taper_h=2.0,
                t_end_h=total_duration_h,
            )
            wf_kind = "matern52_grf"
            event_params: Dict[str, Any] = {
                "waveform_kind": wf_kind,
                "ell_t_thru_h": wf.ell_t_thru_h,
                "ell_t_zeta_h": wf.ell_t_zeta_h,
                "t_onset_h": steady_prefix_h,
                "t_taper_h": 2.0,
            }
        else:
            wf = build_schroeder_multisine_waveform(
                rng=rng_phys,
                m_ss_kg_s=m_ss_kg_s,
                m_steady_kg=m_steady_est_kg,
                k_harm=16,
                f_min_inv_h=1.0 / 72.0,
                f_max_inv_h=1.0 / 3.0,
                t_onset_h=steady_prefix_h,
                t_taper_h=2.0,
                t_end_h=total_duration_h,
            )
            wf_kind = "schroeder_multisine"
            event_params = {
                "waveform_kind": wf_kind,
                "k_harm": 16,
                "f_min_inv_h": 1.0 / 72.0,
                "f_max_inv_h": 1.0 / 3.0,
                "t_onset_h": steady_prefix_h,
                "t_taper_h": 2.0,
            }

        specs.append(
            ScenarioSpec(
                scenario_id=f"{pack_name}__s{idx:04d}",
                campaign_id=pack_name,
                sobol_idx=idx,
                seed_hex=seed_hex,
                seed_int=seed_int,
                alpha_eps=alpha_eps,
                k_c=k_c,
                lhs_eps_drift_prior_kg_s=eps_drift,
                p_anchor_bar=p_anchor_bar,
                m_ss_kg_s=m_ss_kg_s,
                dT_season_K=dT_season_K,
                alpha_T_diurnal=alpha_T_diurnal,
                m_max_feasible_kg_s=float(m_upper),
                p_out_steady_bar=p_out_steady_bar,
                m_steady_est_kg=m_steady_est_kg,
                T_in_base_K=T_in_base_K,
                T_out_base_K=T_out_base_K,
                event_family="ood_functional",
                history_pattern=wf_kind,
                thermal_regime=thermal_regime,
                stratum_key=f"ood_functional__{wf_kind}__{thermal_regime}",
                is_steady_prefix=True,
                split=pack_name,
                total_duration_h=float(total_duration_h),
                steady_prefix_h=float(steady_prefix_h),
                base_cadence_s=int(base_cadence_s),
                n_nodes=int(n_nodes),
                thermal_mode=str(thermal_mode),
                capacitance_policy=str(capacitance_policy),
                is_ood=True,
                ood_pack_name=pack_name,
                event_params=event_params,
                custom_flow_waveform=wf,
            )
        )

    return specs


# ---------------------------------------------------------------------------
# Unified OOD Pack Orchestrator
# ---------------------------------------------------------------------------


def generate_ood_packs(
    *,
    ood_counts: Optional[Mapping[str, int]] = None,
    master_seed: int = 20261204,
    omega_bounds: Optional[OmegaBounds] = None,
    total_duration_h: float = 240.0,
    steady_prefix_h: float = 48.0,
    base_cadence_s: int = 900,
    n_nodes: int = DEFAULT_N_NODES,
    thermal_mode: str = "pchip_instant",
    capacitance_policy: str = "inlet",
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> Dict[str, List[ScenarioSpec]]:
    """
    Generate all configured frozen OOD packs, returning a mapping
    `{pack_name: list[ScenarioSpec]}`.
    """
    counts = dict(
        ood_counts
        if ood_counts is not None
        else {
            OOD_PACK_AMPLITUDE: 30,
            OOD_PACK_CORNER_MHE: 30,
            OOD_PACK_FUNCTIONAL: 30,
        }
    )
    feas = solver if solver is not None else get_steady_feasibility_solver(n_nodes=n_nodes)
    packs: Dict[str, List[ScenarioSpec]] = {}

    for pack_name, n_count in counts.items():
        n_int = int(n_count)
        if n_int <= 0:
            continue
        if pack_name == OOD_PACK_AMPLITUDE:
            packs[pack_name] = generate_ood_amplitude_pack(
                n_scenarios=n_int,
                master_seed=master_seed,
                pack_name=pack_name,
                total_duration_h=total_duration_h,
                steady_prefix_h=steady_prefix_h,
                base_cadence_s=base_cadence_s,
                n_nodes=n_nodes,
                thermal_mode=thermal_mode,
                capacitance_policy=capacitance_policy,
                solver=feas,
            )
        elif pack_name == OOD_PACK_CORNER_MHE:
            packs[pack_name] = generate_ood_corner_mhe_pack(
                n_scenarios=n_int,
                master_seed=master_seed,
                pack_name=pack_name,
                total_duration_h=total_duration_h,
                steady_prefix_h=steady_prefix_h,
                base_cadence_s=base_cadence_s,
                n_nodes=n_nodes,
                thermal_mode=thermal_mode,
                capacitance_policy=capacitance_policy,
                solver=feas,
            )
        elif pack_name == OOD_PACK_FUNCTIONAL:
            packs[pack_name] = generate_ood_functional_zeroshot_pack(
                n_scenarios=n_int,
                master_seed=master_seed,
                pack_name=pack_name,
                omega_bounds=omega_bounds,
                total_duration_h=total_duration_h,
                steady_prefix_h=steady_prefix_h,
                base_cadence_s=base_cadence_s,
                n_nodes=n_nodes,
                thermal_mode=thermal_mode,
                capacitance_policy=capacitance_policy,
                solver=feas,
            )
        else:
            raise ValueError(
                f"Unknown OOD pack name {pack_name!r}; expected one of {ALL_OOD_PACK_NAMES}."
            )

    return packs


def generate_ood_packs_from_config(
    config: Union[str, Path, Mapping[str, Any]],
    *,
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> Dict[str, List[ScenarioSpec]]:
    """Convenience entrypoint generating all OOD packs configured in a v4.1 YAML."""
    cfg = load_v4_1_config(config) if isinstance(config, (str, Path)) else dict(config)
    pool_cfg = cfg.get("pool", {})
    eng_cfg = cfg.get("engine_v4", {})
    bounds = OmegaBounds.from_dict(cfg)

    return generate_ood_packs(
        ood_counts=pool_cfg.get("ood_counts"),
        master_seed=int(pool_cfg.get("master_seed", 20261204)),
        omega_bounds=bounds,
        total_duration_h=float(eng_cfg.get("total_duration_h", 240.0)),
        steady_prefix_h=float(eng_cfg.get("steady_prefix_h", 48.0)),
        base_cadence_s=int(eng_cfg.get("base_cadence_s", 900)),
        n_nodes=int(eng_cfg.get("n_nodes", DEFAULT_N_NODES)),
        thermal_mode=str(eng_cfg.get("thermal_mode", "pchip_instant")),
        capacitance_policy=str(eng_cfg.get("capacitance_policy", "inlet")),
        solver=solver,
    )

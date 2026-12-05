"""
High-performance CPU ODE integrators and fused Numba `@njit` kernels for the
PipeTwin-450 1-D transient compressible gas pipeline model.

Implemented methodologies:
1. **SciPy Integrator Suite (`solve_scipy`)**:
   - Explicit: `"RK45"`, `"RK23"`, `"DOP853"`
   - Implicit stiff: `"BDF"`, `"Radau"` with exact `(2N-1)x(2N-1)` sparse banded
     Jacobian topology (`build_sparse_jacobian_structure(N)`, `6N - 5` non-zeros)
   - Supports both the baseline `engine` RHS (`use_fast_rhs=False`) and a compiled
     single-pass fused Numba RHS (`use_fast_rhs=True`).
2. **Fused Single-Pass Numba `@njit(nogil=True)` Kernels**:
   - `fused_pvt_lookup_1d`: computes uniform-grid `(i_p, i_t, u, v)` indices and
     bilinear weights ONCE per query point, writing `(rho, drho_dp, mu)` into
     pre-allocated work buffers instead of 3-4 redundant table traversals.
   - `solve_numba_rk4`: zero-Python-call fixed-step 4th-order Runge-Kutta loop
     with pre-allocated stage scratchpad and CFL safety guard.
   - `solve_numba_rk45`: zero-Python-call adaptive Dormand-Prince 5(4) FSAL
     integrator with 4th-order dense output polynomial interpolation matching
     `scipy.integrate.RK45` to machine precision.
3. **Multi-Core Parallel Batch Solvers (`@njit(parallel=True, nogil=True)`)**:
   - `solve_numba_batch_prange` (RK4 across `numba.prange(B)`)
   - `solve_numba_batch_rk45_prange` (independent adaptive RK45 per scenario across
     `numba.prange(B)` CPU threads)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Set, Tuple

import numpy as np
from numba import njit, prange
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.rk import RK45 as _SCIPY_RK45
from scipy.sparse import csc_matrix

from .common import (
    GRAVITY,
    BenchmarkCase,
    compute_cfl_safe_dt,
    make_output_grid,
)

SUPPORTED_SCIPY_METHODS = ("RK45", "RK23", "DOP853", "BDF", "Radau")

# Exact Dormand-Prince RK45 dense-output polynomial matrix P of shape (7, 4)
_RK45_P: np.ndarray = np.ascontiguousarray(_SCIPY_RK45.P, dtype=np.float64)

# Track first-time JIT compilation latencies separately from warm solver execution
_WARMED_KERNELS: Set[str] = set()
_FIRST_JIT_COMPILE_S: Dict[str, float] = {}


def build_sparse_jacobian_structure(n_nodes: int) -> csc_matrix:
    """
    Construct the exact `(2N - 1) x (2N - 1)` sparse Jacobian sparsity pattern
    for the 1-D staggered-grid pipeline PDE (`6N - 5` structural non-zeros).

    Matches `engine.simulation.build_staggered_jacobian_sparsity(n_nodes)` without
    Python `lil_matrix` row-insertion overhead.
    """
    if n_nodes < 2:
        raise ValueError(f"n_nodes must be >= 2, got {n_nodes}")

    dim = 2 * n_nodes - 1
    rows = []
    cols = []

    # Mass conservation rows i = 0..N-1 (state P_i depends on P_i, m_{i-1}, m_i)
    for i in range(n_nodes):
        rows.append(i)
        cols.append(i)
        if i > 0:
            rows.append(i)
            cols.append(n_nodes + i - 1)
        if i < n_nodes - 1:
            rows.append(i)
            cols.append(n_nodes + i)

    # Momentum conservation rows N+j, j = 0..N-2 (state m_j depends on m_j, P_j, P_{j+1})
    for j in range(n_nodes - 1):
        r = n_nodes + j
        rows.extend((r, r, r))
        cols.extend((j, j + 1, r))

    data = np.ones(len(rows), dtype=np.int8)
    return csc_matrix((data, (rows, cols)), shape=(dim, dim))


@njit(nogil=True, cache=True)
def fused_pvt_lookup_1d(
    P: np.ndarray,
    T: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    out_rho: np.ndarray,
    out_drho: np.ndarray,
    out_mu: np.ndarray,
) -> None:
    """
    Fused single-pass 2-D uniform-grid bilinear PVT interpolator.

    Computes clamped cell indices `(p_idx, t_idx)` and local fractional coordinates
    `(u, v)` ONCE per node/segment `i` instead of repeating index arithmetic across
    3-4 separate table calls, writing directly into pre-allocated buffers.
    """
    n = P.shape[0]
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    for i in range(n):
        p_val = P[i]
        t_val = T[i]

        if p_val <= P_min:
            p_idx = 0
            u = 0.0
        elif p_val >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_val - P_min) * inv_dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        if t_val <= T_min:
            t_idx = 0
            v = 0.0
        elif t_val >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_val - T_min) * inv_dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        w00 = (1.0 - u) * (1.0 - v)
        w10 = u * (1.0 - v)
        w01 = (1.0 - u) * v
        w11 = u * v

        p1 = p_idx + 1
        t1 = t_idx + 1

        out_rho[i] = (
            w00 * rho_grid[p_idx, t_idx]
            + w10 * rho_grid[p1, t_idx]
            + w01 * rho_grid[p_idx, t1]
            + w11 * rho_grid[p1, t1]
        )
        out_drho[i] = (
            w00 * drho_dp_grid[p_idx, t_idx]
            + w10 * drho_dp_grid[p1, t_idx]
            + w01 * drho_dp_grid[p_idx, t1]
            + w11 * drho_dp_grid[p1, t1]
        )
        out_mu[i] = (
            w00 * mu_grid[p_idx, t_idx]
            + w10 * mu_grid[p1, t_idx]
            + w01 * mu_grid[p_idx, t1]
            + w11 * mu_grid[p1, t1]
        )


@njit(nogil=True, cache=True)
def _interp_schedule_scalar(
    t: float, schedule_t: np.ndarray, values: np.ndarray
) -> float:
    """
    Piecewise-linear schedule evaluation with boundary clamping matching
    `scipy.interpolate.interp1d(..., kind='linear', bounds_error=False, fill_value=(v[0], v[-1]))`.
    """
    k_len = schedule_t.shape[0]
    if t <= schedule_t[0]:
        return values[0]
    if t >= schedule_t[k_len - 1]:
        return values[k_len - 1]

    if k_len <= 12:
        idx = 0
        while idx < k_len - 2 and schedule_t[idx + 1] <= t:
            idx += 1
    else:
        lo = 0
        hi = k_len - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if schedule_t[mid] <= t:
                lo = mid
            else:
                hi = mid
        idx = lo if lo < k_len - 2 else k_len - 2

    t0 = schedule_t[idx]
    t1 = schedule_t[idx + 1]
    v0 = values[idx]
    v1 = values[idx + 1]
    dt_seg = t1 - t0
    if dt_seg <= 0.0 or v0 == v1:
        return v0
    alpha = (t - t0) / dt_seg
    return v0 + alpha * (v1 - v0)


@njit(nogil=True, cache=True)
def _fused_rhs_inplace(
    t: float,
    y: np.ndarray,
    dydt: np.ndarray,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched: np.ndarray,
    m_out_sched: np.ndarray,
    T_in_sched: np.ndarray,
    T_out_sched: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
) -> None:
    """
    Zero-allocation single-pass semi-discrete ODE RHS writing `dy/dt` into `dydt`.

    Exact mathematical parity with `engine/transient_kernels.py`, `engine/properties.py`,
    and `engine/friction.py`:
    - Nodal loop computes `T_i`, clamps `drho_dp` at `1e-10`, forms
      `C_i = kc * (w_i * A * dx) * drho_dp` with staggered endpoint half-cell
      weights `w = [0.5, 1.0, ..., 1.0, 0.5]`, and writes `dP_i/dt` for `i = 0..N-1`.
    - Segment loop computes midpoint `(P_seg, T_seg)` once, fetches `(rho_seg, mu_seg)` in one
      shared bilinear index pass, evaluates exact laminar/Haaland `f`, and writes `dm_j/dt`.
    """
    n_seg = n_nodes - 1
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT
    inv_dP = 1.0 / dP
    inv_dT = 1.0 / dT

    T_in_t = _interp_schedule_scalar(t, schedule_t, T_in_sched)
    T_out_t = _interp_schedule_scalar(t, schedule_t, T_out_sched)
    dT_span = T_out_t - T_in_t

    m_in_t = _interp_schedule_scalar(t, schedule_t, m_in_sched)
    m_out_t = _interp_schedule_scalar(t, schedule_t, m_out_sched)

    V_nom = area * dx

    # 1. Mass conservation across N pressure nodes
    for i in range(n_nodes):
        p_val = y[i]
        t_val = T_in_t + f_shape[i] * dT_span

        if p_val <= P_min:
            p_idx = 0
            u = 0.0
        elif p_val >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_val - P_min) * inv_dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        if t_val <= T_min:
            t_idx = 0
            v = 0.0
        elif t_val >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_val - T_min) * inv_dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        drho = (
            (1.0 - u) * (1.0 - v) * drho_dp_grid[p_idx, t_idx]
            + u * (1.0 - v) * drho_dp_grid[p_idx + 1, t_idx]
            + (1.0 - u) * v * drho_dp_grid[p_idx, t_idx + 1]
            + u * v * drho_dp_grid[p_idx + 1, t_idx + 1]
        )
        if not np.isfinite(drho) or drho <= 0.0:
            drho = 1e-10

        w_i = 0.5 if (n_nodes >= 2 and (i == 0 or i == n_seg)) else 1.0
        c_local = kc_multiplier * (w_i * V_nom) * drho
        inflow = m_in_t if i == 0 else y[n_nodes + i - 1]
        outflow = m_out_t if i == n_seg else y[n_nodes + i]
        dydt[i] = (inflow - outflow) / c_local

    # 2. Momentum conservation across N - 1 segments (single PVT index lookup per segment)
    inv_L_seg = area / dx
    term1 = (eps_D / 3.7) ** 1.11
    fric_geom = dx / (2.0 * diameter * area * area)

    for j in range(n_seg):
        p_j = y[j]
        p_jp1 = y[j + 1]
        p_seg = 0.5 * (p_j + p_jp1)

        T_j = T_in_t + f_shape[j] * dT_span
        T_jp1 = T_in_t + f_shape[j + 1] * dT_span
        t_seg = 0.5 * (T_j + T_jp1)

        if p_seg <= P_min:
            p_idx = 0
            u = 0.0
        elif p_seg >= P_max:
            p_idx = nP - 2
            u = 1.0
        else:
            p_float = (p_seg - P_min) * inv_dP
            p_idx = int(p_float)
            if p_idx >= nP - 1:
                p_idx = nP - 2
                u = 1.0
            else:
                u = p_float - p_idx

        if t_seg <= T_min:
            t_idx = 0
            v = 0.0
        elif t_seg >= T_max:
            t_idx = nT - 2
            v = 1.0
        else:
            t_float = (t_seg - T_min) * inv_dT
            t_idx = int(t_float)
            if t_idx >= nT - 1:
                t_idx = nT - 2
                v = 1.0
            else:
                v = t_float - t_idx

        w00 = (1.0 - u) * (1.0 - v)
        w10 = u * (1.0 - v)
        w01 = (1.0 - u) * v
        w11 = u * v
        p1 = p_idx + 1
        t1 = t_idx + 1

        rho_avg = (
            w00 * rho_grid[p_idx, t_idx]
            + w10 * rho_grid[p1, t_idx]
            + w01 * rho_grid[p_idx, t1]
            + w11 * rho_grid[p1, t1]
        )
        if not np.isfinite(rho_avg) or rho_avg <= 0.0:
            dydt[n_nodes + j] = 0.0
            continue

        mu_avg = (
            w00 * mu_grid[p_idx, t_idx]
            + w10 * mu_grid[p1, t_idx]
            + w01 * mu_grid[p_idx, t1]
            + w11 * mu_grid[p1, t1]
        )

        m_j = y[n_nodes + j]
        v_flow = m_j / (rho_avg * area)
        re = abs(rho_avg * v_flow * diameter / mu_avg)

        if re >= 1e-3 and np.isfinite(re):
            if re < 2300.0:
                f_val = 64.0 / re
            else:
                f_inv_sqrt = -1.8 * math.log10(term1 + 6.9 / re + 1e-30)
                f_val = (1.0 / f_inv_sqrt) ** 2
        else:
            f_val = 0.0

        friction_term = (f_val * fric_geom / rho_avg) * m_j * abs(m_j)
        gravity_term = rho_avg * g * dz[j]
        dydt[n_nodes + j] = inv_L_seg * (p_j - p_jp1 - friction_term - gravity_term)


@njit(nogil=True, cache=True)
def _fused_rhs_alloc(
    t: float,
    y: np.ndarray,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched: np.ndarray,
    m_out_sched: np.ndarray,
    T_in_sched: np.ndarray,
    T_out_sched: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
) -> np.ndarray:
    """Wrapper returning a freshly allocated `dydt` vector for `scipy.integrate.solve_ivp`."""
    dydt = np.empty(y.shape[0], dtype=np.float64)
    _fused_rhs_inplace(
        t,
        y,
        dydt,
        n_nodes,
        area,
        diameter,
        dx,
        eps_D,
        kc_multiplier,
        g,
        dz,
        f_shape,
        schedule_t,
        m_in_sched,
        m_out_sched,
        T_in_sched,
        T_out_sched,
        P_min,
        dP,
        nP,
        T_min,
        dT,
        nT,
        rho_grid,
        drho_dp_grid,
        mu_grid,
    )
    return dydt


@njit(nogil=True, cache=True)
def _rk4_trajectory_kernel(
    P_init: np.ndarray,
    m_init: np.ndarray,
    t_eval: np.ndarray,
    dt_target: float,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched: np.ndarray,
    m_out_sched: np.ndarray,
    T_in_sched: np.ndarray,
    T_out_sched: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    P_out: np.ndarray,
    m_out: np.ndarray,
) -> Tuple[int, int]:
    """
    Single-trajectory zero-Python-call classical 4th-order Runge-Kutta (`RK4`)
    integrator stepping across `t_eval` output checkpoints.
    """
    dim = 2 * n_nodes - 1
    n_seg = n_nodes - 1
    n_out = t_eval.shape[0]

    y = np.empty(dim, dtype=np.float64)
    y_tmp = np.empty(dim, dtype=np.float64)
    k1 = np.empty(dim, dtype=np.float64)
    k2 = np.empty(dim, dtype=np.float64)
    k3 = np.empty(dim, dtype=np.float64)
    k4 = np.empty(dim, dtype=np.float64)

    for i in range(n_nodes):
        y[i] = P_init[i]
        P_out[0, i] = P_init[i]
    for j in range(n_seg):
        y[n_nodes + j] = m_init[j]
        m_out[0, j] = m_init[j]

    total_steps = 0
    for out_idx in range(1, n_out):
        t_start = t_eval[out_idx - 1]
        t_target = t_eval[out_idx]
        span = t_target - t_start
        n_sub = int(math.ceil(span / dt_target - 1e-12))
        if n_sub < 1:
            n_sub = 1
        h = span / n_sub
        half_h = 0.5 * h
        sixth_h = h / 6.0

        for s in range(n_sub):
            t_curr = t_start + s * h
            _fused_rhs_inplace(
                t_curr,
                y,
                k1,
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )
            for idx in range(dim):
                y_tmp[idx] = y[idx] + half_h * k1[idx]

            _fused_rhs_inplace(
                t_curr + half_h,
                y_tmp,
                k2,
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )
            for idx in range(dim):
                y_tmp[idx] = y[idx] + half_h * k2[idx]

            _fused_rhs_inplace(
                t_curr + half_h,
                y_tmp,
                k3,
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )
            for idx in range(dim):
                y_tmp[idx] = y[idx] + h * k3[idx]

            _fused_rhs_inplace(
                t_curr + h,
                y_tmp,
                k4,
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )
            for idx in range(dim):
                y[idx] = y[idx] + sixth_h * (
                    k1[idx] + 2.0 * k2[idx] + 2.0 * k3[idx] + k4[idx]
                )
            total_steps += 1

        for i in range(n_nodes):
            P_out[out_idx, i] = y[i]
        for j in range(n_seg):
            m_out[out_idx, j] = y[n_nodes + j]

    return total_steps, 4 * total_steps


@njit(nogil=True, cache=True)
def _rk45_trajectory_kernel(
    P_init: np.ndarray,
    m_init: np.ndarray,
    t_eval: np.ndarray,
    t_end: float,
    rtol: float,
    atol: float,
    max_step: float,
    P_dense: np.ndarray,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched: np.ndarray,
    m_out_sched: np.ndarray,
    T_in_sched: np.ndarray,
    T_out_sched: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    P_out: np.ndarray,
    m_out: np.ndarray,
) -> Tuple[int, int, int]:
    """
    Single-trajectory Dormand-Prince RK45(4) FSAL adaptive integrator with exact
    4th-order dense output polynomial interpolation (`_SCIPY_RK45.P`), compiled
    entirely in `@njit(nogil=True)` with zero heap allocations inside the step loop.
    """
    dim = 2 * n_nodes - 1
    n_seg = n_nodes - 1
    n_out = t_eval.shape[0]
    inv_dim = 1.0 / dim

    # Dormand-Prince Butcher tableau constants (exact rationals)
    c2 = 0.2
    c3 = 0.3
    c4 = 0.8
    c5 = 8.0 / 9.0

    a21 = 0.2
    a31 = 3.0 / 40.0
    a32 = 9.0 / 40.0
    a41 = 44.0 / 45.0
    a42 = -56.0 / 15.0
    a43 = 32.0 / 9.0
    a51 = 19372.0 / 6561.0
    a52 = -25360.0 / 2187.0
    a53 = 64448.0 / 6561.0
    a54 = -212.0 / 729.0
    a61 = 9017.0 / 3168.0
    a62 = -355.0 / 33.0
    a63 = 46732.0 / 5247.0
    a64 = 49.0 / 176.0
    a65 = -5103.0 / 18656.0

    b1 = 35.0 / 384.0
    b3 = 500.0 / 1113.0
    b4 = 125.0 / 192.0
    b5 = -2187.0 / 6784.0
    b6 = 11.0 / 84.0

    # SciPy RK45.E error coefficients (5th - 4th embedded pair)
    e1 = -71.0 / 57600.0
    e3 = 71.0 / 16695.0
    e4 = -71.0 / 1920.0
    e5 = 17253.0 / 339200.0
    e6 = -22.0 / 525.0
    e7 = 1.0 / 40.0

    safety = 0.9
    min_factor = 0.2
    max_factor = 10.0
    err_exp = -0.2

    y = np.empty(dim, dtype=np.float64)
    y_new = np.empty(dim, dtype=np.float64)
    y_stage = np.empty(dim, dtype=np.float64)
    K = np.empty((7, dim), dtype=np.float64)

    for i in range(n_nodes):
        y[i] = P_init[i]
    for j in range(n_seg):
        y[n_nodes + j] = m_init[j]

    out_ptr = 0
    while out_ptr < n_out and t_eval[out_ptr] <= 0.0:
        for i in range(n_nodes):
            P_out[out_ptr, i] = y[i]
        for j in range(n_seg):
            m_out[out_ptr, j] = y[n_nodes + j]
        out_ptr += 1

    # Initial RHS evaluation K[0] = f(0, y0)
    _fused_rhs_inplace(
        0.0,
        y,
        K[0],
        n_nodes,
        area,
        diameter,
        dx,
        eps_D,
        kc_multiplier,
        g,
        dz,
        f_shape,
        schedule_t,
        m_in_sched,
        m_out_sched,
        T_in_sched,
        T_out_sched,
        P_min,
        dP,
        nP,
        T_min,
        dT,
        nT,
        rho_grid,
        drho_dp_grid,
        mu_grid,
    )
    n_fev = 1

    # SciPy `select_initial_step` heuristic
    sum_d0 = 0.0
    sum_d1 = 0.0
    for idx in range(dim):
        sc = atol + abs(y[idx]) * rtol
        r0 = y[idx] / sc
        r1 = K[0, idx] / sc
        sum_d0 += r0 * r0
        sum_d1 += r1 * r1
    d0 = math.sqrt(sum_d0 * inv_dim)
    d1 = math.sqrt(sum_d1 * inv_dim)

    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1
    if h0 > max_step:
        h0 = max_step

    for idx in range(dim):
        y_stage[idx] = y[idx] + h0 * K[0, idx]
    _fused_rhs_inplace(
        h0,
        y_stage,
        K[1],
        n_nodes,
        area,
        diameter,
        dx,
        eps_D,
        kc_multiplier,
        g,
        dz,
        f_shape,
        schedule_t,
        m_in_sched,
        m_out_sched,
        T_in_sched,
        T_out_sched,
        P_min,
        dP,
        nP,
        T_min,
        dT,
        nT,
        rho_grid,
        drho_dp_grid,
        mu_grid,
    )
    n_fev += 1

    sum_d2 = 0.0
    for idx in range(dim):
        sc = atol + abs(y[idx]) * rtol
        df = (K[1, idx] - K[0, idx]) / sc
        sum_d2 += df * df
    d2 = math.sqrt(sum_d2 * inv_dim) / max(h0, 1e-30)

    max_d1_d2 = d1 if d1 > d2 else d2
    if max_d1_d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max_d1_d2) ** 0.2

    h_abs = 100.0 * h0
    if h1 < h_abs:
        h_abs = h1
    if max_step < h_abs:
        h_abs = max_step

    t = 0.0
    n_steps = 0
    n_rejected = 0

    while t < t_end:
        min_step = 1e-12 * max(1.0, t)
        if h_abs > max_step:
            h_abs = max_step
        if h_abs < min_step:
            h_abs = min_step

        step_accepted = False
        step_rejected = False

        while not step_accepted:
            h = h_abs
            t_new = t + h
            if t_new >= t_end - 1e-13:
                t_new = t_end
                h = t_new - t
                h_abs = h

            # Stage 2
            for idx in range(dim):
                y_stage[idx] = y[idx] + h * a21 * K[0, idx]
            _fused_rhs_inplace(
                t + c2 * h,
                y_stage,
                K[1],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

            # Stage 3
            for idx in range(dim):
                y_stage[idx] = y[idx] + h * (a31 * K[0, idx] + a32 * K[1, idx])
            _fused_rhs_inplace(
                t + c3 * h,
                y_stage,
                K[2],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

            # Stage 4
            for idx in range(dim):
                y_stage[idx] = y[idx] + h * (
                    a41 * K[0, idx] + a42 * K[1, idx] + a43 * K[2, idx]
                )
            _fused_rhs_inplace(
                t + c4 * h,
                y_stage,
                K[3],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

            # Stage 5
            for idx in range(dim):
                y_stage[idx] = y[idx] + h * (
                    a51 * K[0, idx]
                    + a52 * K[1, idx]
                    + a53 * K[2, idx]
                    + a54 * K[3, idx]
                )
            _fused_rhs_inplace(
                t + c5 * h,
                y_stage,
                K[4],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

            # Stage 6
            for idx in range(dim):
                y_stage[idx] = y[idx] + h * (
                    a61 * K[0, idx]
                    + a62 * K[1, idx]
                    + a63 * K[2, idx]
                    + a64 * K[3, idx]
                    + a65 * K[4, idx]
                )
            _fused_rhs_inplace(
                t + h,
                y_stage,
                K[5],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

            # 5th-order candidate state y_new
            for idx in range(dim):
                y_new[idx] = y[idx] + h * (
                    b1 * K[0, idx]
                    + b3 * K[2, idx]
                    + b4 * K[3, idx]
                    + b5 * K[4, idx]
                    + b6 * K[5, idx]
                )

            # Stage 7 (FSAL): evaluate at (t_new, y_new)
            _fused_rhs_inplace(
                t_new,
                y_new,
                K[6],
                n_nodes,
                area,
                diameter,
                dx,
                eps_D,
                kc_multiplier,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )
            n_fev += 6

            # Weighted RMS error norm matching SciPy's RK45._estimate_error_norm
            err_sq_sum = 0.0
            for idx in range(dim):
                ay0 = abs(y[idx])
                ay1 = abs(y_new[idx])
                max_y = ay0 if ay0 > ay1 else ay1
                sc = atol + max_y * rtol
                err_i = h * (
                    e1 * K[0, idx]
                    + e3 * K[2, idx]
                    + e4 * K[3, idx]
                    + e5 * K[4, idx]
                    + e6 * K[5, idx]
                    + e7 * K[6, idx]
                )
                ratio = err_i / sc
                err_sq_sum += ratio * ratio

            err_norm = math.sqrt(err_sq_sum * inv_dim)

            if err_norm < 1.0 or h_abs <= min_step * 1.01:
                if err_norm == 0.0:
                    factor = max_factor
                else:
                    factor = safety * (err_norm ** err_exp)
                    if factor > max_factor:
                        factor = max_factor
                if step_rejected and factor > 1.0:
                    factor = 1.0
                h_abs = h_abs * factor
                step_accepted = True
            else:
                factor = safety * (err_norm ** err_exp)
                if factor < min_factor:
                    factor = min_factor
                h_abs = h_abs * factor
                step_rejected = True
                n_rejected += 1

        # Evaluate dense output for all `t_eval` points falling in `(t, t_new]`
        while out_ptr < n_out and t_eval[out_ptr] <= t_new + 1e-13:
            t_q = t_eval[out_ptr]
            if abs(t_q - t_new) <= 1e-13 or h <= 0.0:
                for i in range(n_nodes):
                    P_out[out_ptr, i] = y_new[i]
                for j in range(n_seg):
                    m_out[out_ptr, j] = y_new[n_nodes + j]
            else:
                x = (t_q - t) / h
                x2 = x * x
                x3 = x2 * x
                x4 = x3 * x
                for i in range(n_nodes):
                    acc = 0.0
                    for s_idx in range(7):
                        k_val = K[s_idx, i]
                        acc += k_val * (
                            P_dense[s_idx, 0] * x
                            + P_dense[s_idx, 1] * x2
                            + P_dense[s_idx, 2] * x3
                            + P_dense[s_idx, 3] * x4
                        )
                    P_out[out_ptr, i] = y[i] + h * acc
                for j in range(n_seg):
                    idx_m = n_nodes + j
                    acc = 0.0
                    for s_idx in range(7):
                        k_val = K[s_idx, idx_m]
                        acc += k_val * (
                            P_dense[s_idx, 0] * x
                            + P_dense[s_idx, 1] * x2
                            + P_dense[s_idx, 2] * x3
                            + P_dense[s_idx, 3] * x4
                        )
                    m_out[out_ptr, j] = y[idx_m] + h * acc
            out_ptr += 1

        # Advance state and FSAL derivative K[0] <- K[6]
        for idx in range(dim):
            y[idx] = y_new[idx]
            K[0, idx] = K[6, idx]
        t = t_new
        n_steps += 1

    return n_steps, n_fev, n_rejected


@njit(parallel=True, nogil=True, cache=True)
def _batch_rk4_prange_kernel(
    P_init_batch: np.ndarray,
    m_init_batch: np.ndarray,
    t_eval: np.ndarray,
    dt_target: float,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched_batch: np.ndarray,
    m_out_sched_batch: np.ndarray,
    T_in_sched_batch: np.ndarray,
    T_out_sched_batch: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    P_out_batch: np.ndarray,
    m_out_batch: np.ndarray,
    steps_per_traj: np.ndarray,
    evals_per_traj: np.ndarray,
) -> None:
    """Multi-core `numba.prange(B)` batch RK4 driver across `B` scenarios."""
    B = P_init_batch.shape[0]
    for b in prange(B):
        s_cnt, f_cnt = _rk4_trajectory_kernel(
            P_init_batch[b],
            m_init_batch[b],
            t_eval,
            dt_target,
            n_nodes,
            area,
            diameter,
            dx,
            eps_D,
            kc_multiplier,
            g,
            dz,
            f_shape,
            schedule_t,
            m_in_sched_batch[b],
            m_out_sched_batch[b],
            T_in_sched_batch[b],
            T_out_sched_batch[b],
            P_min,
            dP,
            nP,
            T_min,
            dT,
            nT,
            rho_grid,
            drho_dp_grid,
            mu_grid,
            P_out_batch[b],
            m_out_batch[b],
        )
        steps_per_traj[b] = s_cnt
        evals_per_traj[b] = f_cnt


@njit(parallel=True, nogil=True, cache=True)
def _batch_rk45_prange_kernel(
    P_init_batch: np.ndarray,
    m_init_batch: np.ndarray,
    t_eval: np.ndarray,
    t_end: float,
    rtol: float,
    atol: float,
    max_step: float,
    P_dense: np.ndarray,
    n_nodes: int,
    area: float,
    diameter: float,
    dx: float,
    eps_D: float,
    kc_multiplier: float,
    g: float,
    dz: np.ndarray,
    f_shape: np.ndarray,
    schedule_t: np.ndarray,
    m_in_sched_batch: np.ndarray,
    m_out_sched_batch: np.ndarray,
    T_in_sched_batch: np.ndarray,
    T_out_sched_batch: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: np.ndarray,
    drho_dp_grid: np.ndarray,
    mu_grid: np.ndarray,
    P_out_batch: np.ndarray,
    m_out_batch: np.ndarray,
    steps_per_traj: np.ndarray,
    evals_per_traj: np.ndarray,
    rej_per_traj: np.ndarray,
) -> None:
    """
    Multi-core `numba.prange(B)` adaptive Dormand-Prince RK45 batch driver.
    Each thread advances its scenario with its own independent adaptive step size!
    """
    B = P_init_batch.shape[0]
    for b in prange(B):
        s_cnt, f_cnt, r_cnt = _rk45_trajectory_kernel(
            P_init_batch[b],
            m_init_batch[b],
            t_eval,
            t_end,
            rtol,
            atol,
            max_step,
            P_dense,
            n_nodes,
            area,
            diameter,
            dx,
            eps_D,
            kc_multiplier,
            g,
            dz,
            f_shape,
            schedule_t,
            m_in_sched_batch[b],
            m_out_sched_batch[b],
            T_in_sched_batch[b],
            T_out_sched_batch[b],
            P_min,
            dP,
            nP,
            T_min,
            dT,
            nT,
            rho_grid,
            drho_dp_grid,
            mu_grid,
            P_out_batch[b],
            m_out_batch[b],
        )
        steps_per_traj[b] = s_cnt
        evals_per_traj[b] = f_cnt
        rej_per_traj[b] = r_cnt


def solve_scipy(
    case: BenchmarkCase,
    method: str = "RK45",
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_step: float = 14.0,
    use_fast_rhs: bool = False,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Integrate `case` with `scipy.integrate.solve_ivp` using `"RK45"`, `"RK23"`,
    `"DOP853"`, `"BDF"` (with `jac_sparsity`), or `"Radau"` (with `jac_sparsity`).

    When `use_fast_rhs=False`, uses the exact baseline `engine` RHS closure; when
    `use_fast_rhs=True`, uses the compiled single-pass Numba RHS `_fused_rhs_alloc`.
    """
    if method not in SUPPORTED_SCIPY_METHODS:
        raise ValueError(
            f"Unsupported SciPy method {method!r}. Expected one of {SUPPORTED_SCIPY_METHODS}."
        )

    N = case.n_nodes
    t_eval = case.t_eval
    y0 = case.y0
    compile_warmup_s = 0.0

    if use_fast_rhs:
        area = case.area
        diameter = case.diameter
        dx = case.dx
        eps_D = case.eps_D
        kc = case.kc_multiplier
        g = case.g
        dz = case.dz
        f_shape = case.f_shape
        schedule_t = case.schedule_t
        m_in_sched = case.m_in_sched
        m_out_sched = case.m_out_sched
        T_in_sched = case.T_in_sched
        T_out_sched = case.T_out_sched
        P_min = case.P_min
        dP = case.dP
        nP = case.nP
        T_min = case.T_min
        dT = case.dT
        nT = case.nT
        rho_grid = case.rho_grid
        drho_dp_grid = case.drho_dp_grid
        mu_grid = case.mu_grid

        def rhs_fn(t: float, y: np.ndarray) -> np.ndarray:
            return _fused_rhs_alloc(
                t,
                y,
                N,
                area,
                diameter,
                dx,
                eps_D,
                kc,
                g,
                dz,
                f_shape,
                schedule_t,
                m_in_sched,
                m_out_sched,
                T_in_sched,
                T_out_sched,
                P_min,
                dP,
                nP,
                T_min,
                dT,
                nT,
                rho_grid,
                drho_dp_grid,
                mu_grid,
            )

        if warmup and "scipy_fast_rhs" not in _WARMED_KERNELS:
            tw0 = time.perf_counter()
            _ = rhs_fn(0.0, y0)
            compile_warmup_s = time.perf_counter() - tw0
            _WARMED_KERNELS.add("scipy_fast_rhs")
            _FIRST_JIT_COMPILE_S["scipy_fast_rhs"] = compile_warmup_s
    else:
        comps = case.build_engine_components()
        rhs_fn = comps["rhs_func"]
        if warmup and "scipy_baseline_rhs" not in _WARMED_KERNELS:
            tw0 = time.perf_counter()
            _ = rhs_fn(0.0, y0)
            compile_warmup_s = time.perf_counter() - tw0
            _WARMED_KERNELS.add("scipy_baseline_rhs")
            _FIRST_JIT_COMPILE_S["scipy_baseline_rhs"] = compile_warmup_s

    solve_kwargs: Dict[str, Any] = {
        "method": method,
        "t_eval": t_eval,
        "rtol": float(rtol),
        "atol": float(atol),
        "max_step": float(max_step),
    }
    if method in ("BDF", "Radau"):
        solve_kwargs["jac_sparsity"] = build_sparse_jacobian_structure(N)

    t0 = time.perf_counter()
    sol = solve_ivp(rhs_fn, (0.0, case.t_end), y0, **solve_kwargs)
    solve_wall_s = time.perf_counter() - t0

    if not sol.success:
        raise RuntimeError(f"solve_scipy({method}) failed: {sol.message}")

    P = np.ascontiguousarray(sol.y[:N, :].T, dtype=np.float64)
    m = np.ascontiguousarray(sol.y[N:, :].T, dtype=np.float64)

    stages_map = {"RK23": 3, "RK45": 6, "DOP853": 12, "BDF": 1, "Radau": 3}
    est_steps = max(1, (int(sol.nfev) - 1) // stages_map.get(method, 6))
    label = f"SciPy_{method}_fastRHS" if use_fast_rhs else f"SciPy_{method}"
    key = "scipy_fast_rhs" if use_fast_rhs else "scipy_baseline_rhs"

    return {
        "method": label,
        "integrator": method,
        "use_fast_rhs": bool(use_fast_rhs),
        "times": t_eval,
        "P": P,
        "m": m,
        "pressures": sol.y[:N, :],
        "mass_flows": sol.y[N:, :],
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "first_jit_compile_s": float(_FIRST_JIT_COMPILE_S.get(key, 0.0)),
        "n_steps": int(est_steps),
        "n_output_points": int(t_eval.size),
        "n_rhs_evals": int(sol.nfev),
        "n_jac_evals": int(getattr(sol, "njev", 0)),
        "n_lu_decomps": int(getattr(sol, "nlu", 0)),
        "n_rejected": 0,
        "sim_hours_per_sec": float((case.t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }


def solve_numba_rk4(
    case: BenchmarkCase,
    dt: float | None = 5.0,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Integrate `case` using the compiled `@njit(nogil=True)` single-pass classical
    RK4 solver with zero Python calls during integration.

    If `dt is None` or `dt` exceeds the acoustic RK4 stability bound (`~0.88 * sqrt(2*kc)*dx/c_max`),
    `dt` is automatically clamped to a CFL-stable step size (recorded in `dt_used`).
    """
    cfl_max = compute_cfl_safe_dt(case, safety=0.88)
    if dt is None:
        dt_used = compute_cfl_safe_dt(case, safety=0.72)
    else:
        dt_used = float(dt)
        # Guard against fine-grid (e.g. N=400) explicit acoustic blow-up
        raw_acoustic_bound = 0.88 * math.sqrt(2.0 * case.kc_multiplier) * case.dx / 380.0
        if dt_used > raw_acoustic_bound:
            dt_used = raw_acoustic_bound

    t_eval = case.t_eval
    N = case.n_nodes
    n_out = t_eval.shape[0]
    compile_warmup_s = 0.0

    if warmup and "numba_rk4" not in _WARMED_KERNELS:
        t_warm = np.array([0.0, min(dt_used, case.t_end)], dtype=np.float64)
        P_w = np.empty((2, N), dtype=np.float64)
        m_w = np.empty((2, N - 1), dtype=np.float64)
        tw0 = time.perf_counter()
        _rk4_trajectory_kernel(
            case.P_init,
            case.m_init,
            t_warm,
            dt_used,
            N,
            case.area,
            case.diameter,
            case.dx,
            case.eps_D,
            case.kc_multiplier,
            case.g,
            case.dz,
            case.f_shape,
            case.schedule_t,
            case.m_in_sched,
            case.m_out_sched,
            case.T_in_sched,
            case.T_out_sched,
            case.P_min,
            case.dP,
            case.nP,
            case.T_min,
            case.dT,
            case.nT,
            case.rho_grid,
            case.drho_dp_grid,
            case.mu_grid,
            P_w,
            m_w,
        )
        compile_warmup_s = time.perf_counter() - tw0
        _WARMED_KERNELS.add("numba_rk4")
        _FIRST_JIT_COMPILE_S["numba_rk4"] = compile_warmup_s

    P_out = np.empty((n_out, N), dtype=np.float64)
    m_out = np.empty((n_out, N - 1), dtype=np.float64)

    t0 = time.perf_counter()
    n_steps, n_fev = _rk4_trajectory_kernel(
        case.P_init,
        case.m_init,
        t_eval,
        dt_used,
        N,
        case.area,
        case.diameter,
        case.dx,
        case.eps_D,
        case.kc_multiplier,
        case.g,
        case.dz,
        case.f_shape,
        case.schedule_t,
        case.m_in_sched,
        case.m_out_sched,
        case.T_in_sched,
        case.T_out_sched,
        case.P_min,
        case.dP,
        case.nP,
        case.T_min,
        case.dT,
        case.nT,
        case.rho_grid,
        case.drho_dp_grid,
        case.mu_grid,
        P_out,
        m_out,
    )
    solve_wall_s = time.perf_counter() - t0

    return {
        "method": "Numba_RK4_fused",
        "integrator": "RK4",
        "dt_requested": dt,
        "dt_used": float(dt_used),
        "cfl_safe_dt": float(cfl_max),
        "times": t_eval,
        "P": P_out,
        "m": m_out,
        "pressures": P_out.T,
        "mass_flows": m_out.T,
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "first_jit_compile_s": float(_FIRST_JIT_COMPILE_S.get("numba_rk4", 0.0)),
        "n_steps": int(n_steps),
        "n_rhs_evals": int(n_fev),
        "n_rejected": 0,
        "sim_hours_per_sec": float((case.t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }


def solve_numba_rk45(
    case: BenchmarkCase,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_step: float = 14.0,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Integrate `case` using the compiled `@njit(nogil=True)` adaptive Dormand-Prince
    RK45(4) FSAL integrator with 4th-order dense output and zero Python calls.
    """
    t_eval = case.t_eval
    N = case.n_nodes
    n_out = t_eval.shape[0]
    compile_warmup_s = 0.0

    if warmup and "numba_rk45" not in _WARMED_KERNELS:
        t_end_w = min(float(max_step), case.t_end)
        t_warm = np.array([0.0, t_end_w], dtype=np.float64)
        P_w = np.empty((2, N), dtype=np.float64)
        m_w = np.empty((2, N - 1), dtype=np.float64)
        tw0 = time.perf_counter()
        _rk45_trajectory_kernel(
            case.P_init,
            case.m_init,
            t_warm,
            t_end_w,
            float(rtol),
            float(atol),
            float(max_step),
            _RK45_P,
            N,
            case.area,
            case.diameter,
            case.dx,
            case.eps_D,
            case.kc_multiplier,
            case.g,
            case.dz,
            case.f_shape,
            case.schedule_t,
            case.m_in_sched,
            case.m_out_sched,
            case.T_in_sched,
            case.T_out_sched,
            case.P_min,
            case.dP,
            case.nP,
            case.T_min,
            case.dT,
            case.nT,
            case.rho_grid,
            case.drho_dp_grid,
            case.mu_grid,
            P_w,
            m_w,
        )
        compile_warmup_s = time.perf_counter() - tw0
        _WARMED_KERNELS.add("numba_rk45")
        _FIRST_JIT_COMPILE_S["numba_rk45"] = compile_warmup_s

    P_out = np.empty((n_out, N), dtype=np.float64)
    m_out = np.empty((n_out, N - 1), dtype=np.float64)

    t0 = time.perf_counter()
    n_steps, n_fev, n_rej = _rk45_trajectory_kernel(
        case.P_init,
        case.m_init,
        t_eval,
        case.t_end,
        float(rtol),
        float(atol),
        float(max_step),
        _RK45_P,
        N,
        case.area,
        case.diameter,
        case.dx,
        case.eps_D,
        case.kc_multiplier,
        case.g,
        case.dz,
        case.f_shape,
        case.schedule_t,
        case.m_in_sched,
        case.m_out_sched,
        case.T_in_sched,
        case.T_out_sched,
        case.P_min,
        case.dP,
        case.nP,
        case.T_min,
        case.dT,
        case.nT,
        case.rho_grid,
        case.drho_dp_grid,
        case.mu_grid,
        P_out,
        m_out,
    )
    solve_wall_s = time.perf_counter() - t0

    return {
        "method": "Numba_RK45_fused",
        "integrator": "RK45",
        "rtol": float(rtol),
        "atol": float(atol),
        "max_step": float(max_step),
        "times": t_eval,
        "P": P_out,
        "m": m_out,
        "pressures": P_out.T,
        "mass_flows": m_out.T,
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "first_jit_compile_s": float(_FIRST_JIT_COMPILE_S.get("numba_rk45", 0.0)),
        "n_steps": int(n_steps),
        "n_rhs_evals": int(n_fev),
        "n_rejected": int(n_rej),
        "sim_hours_per_sec": float((case.t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }


def solve_numba_batch_prange(
    batch_dict: Dict[str, Any],
    dt: float | None = 5.0,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Solve `B` transient scenarios in parallel across CPU threads using `@njit(parallel=True, nogil=True)`
    `numba.prange(B)` and the fused zero-Python-call RK4 kernel.
    """
    B = int(batch_dict["batch_size"])
    N = int(batch_dict["n_nodes"])
    t_end = float(batch_dict["t_end"])
    dt_out = float(batch_dict["dt_out"])
    t_eval = np.ascontiguousarray(
        batch_dict.get("t_eval", make_output_grid(t_end, dt_out)), dtype=np.float64
    )
    n_out = t_eval.shape[0]

    dx = float(batch_dict["dx"])
    kc = float(batch_dict["kc_multiplier"])
    raw_acoustic_bound = 0.88 * math.sqrt(2.0 * kc) * dx / 380.0
    if dt is None:
        dt_used = min(5.0, 0.72 * math.sqrt(2.0 * kc) * dx / 380.0)
    else:
        dt_used = min(float(dt), raw_acoustic_bound)

    compile_warmup_s = 0.0
    if warmup and "numba_batch_rk4" not in _WARMED_KERNELS:
        t_warm = np.array([0.0, min(dt_used, t_end)], dtype=np.float64)
        P_w = np.empty((1, 2, N), dtype=np.float64)
        m_w = np.empty((1, 2, N - 1), dtype=np.float64)
        st_w = np.empty(1, dtype=np.int64)
        ev_w = np.empty(1, dtype=np.int64)
        tw0 = time.perf_counter()
        _batch_rk4_prange_kernel(
            batch_dict["P_init"][:1],
            batch_dict["m_init"][:1],
            t_warm,
            dt_used,
            N,
            float(batch_dict["area"]),
            float(batch_dict["diameter"]),
            dx,
            float(batch_dict["eps_D"]),
            kc,
            float(batch_dict.get("g", GRAVITY)),
            batch_dict["dz"],
            batch_dict["f_shape"],
            batch_dict["schedule_t"],
            batch_dict["m_in_sched"][:1],
            batch_dict["m_out_sched"][:1],
            batch_dict["T_in_sched"][:1],
            batch_dict["T_out_sched"][:1],
            float(batch_dict["P_min"]),
            float(batch_dict["dP"]),
            int(batch_dict["nP"]),
            float(batch_dict["T_min"]),
            float(batch_dict["dT"]),
            int(batch_dict["nT"]),
            batch_dict["rho_grid"],
            batch_dict["drho_dp_grid"],
            batch_dict["mu_grid"],
            P_w,
            m_w,
            st_w,
            ev_w,
        )
        compile_warmup_s = time.perf_counter() - tw0
        _WARMED_KERNELS.add("numba_batch_rk4")
        _FIRST_JIT_COMPILE_S["numba_batch_rk4"] = compile_warmup_s

    P_out = np.empty((B, n_out, N), dtype=np.float64)
    m_out = np.empty((B, n_out, N - 1), dtype=np.float64)
    steps_arr = np.empty(B, dtype=np.int64)
    evals_arr = np.empty(B, dtype=np.int64)

    t0 = time.perf_counter()
    _batch_rk4_prange_kernel(
        batch_dict["P_init"],
        batch_dict["m_init"],
        t_eval,
        dt_used,
        N,
        float(batch_dict["area"]),
        float(batch_dict["diameter"]),
        dx,
        float(batch_dict["eps_D"]),
        kc,
        float(batch_dict.get("g", GRAVITY)),
        batch_dict["dz"],
        batch_dict["f_shape"],
        batch_dict["schedule_t"],
        batch_dict["m_in_sched"],
        batch_dict["m_out_sched"],
        batch_dict["T_in_sched"],
        batch_dict["T_out_sched"],
        float(batch_dict["P_min"]),
        float(batch_dict["dP"]),
        int(batch_dict["nP"]),
        float(batch_dict["T_min"]),
        float(batch_dict["dT"]),
        int(batch_dict["nT"]),
        batch_dict["rho_grid"],
        batch_dict["drho_dp_grid"],
        batch_dict["mu_grid"],
        P_out,
        m_out,
        steps_arr,
        evals_arr,
    )
    solve_wall_s = time.perf_counter() - t0

    return {
        "method": "Numba_Batch_RK4_prange",
        "backend": "numba_prange",
        "integrator": "rk4",
        "batch_size": B,
        "dt_used": float(dt_used),
        "times": t_eval,
        "P": P_out,
        "m": m_out,
        "P_final": P_out[:, -1, :],
        "m_final": m_out[:, -1, :],
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "first_jit_compile_s": float(_FIRST_JIT_COMPILE_S.get("numba_batch_rk4", 0.0)),
        "n_steps": int(steps_arr[0]),
        "total_rhs_evals": int(np.sum(evals_arr)),
        "mean_rhs_evals": float(np.mean(evals_arr)),
        "scenarios_per_sec": float(B / max(solve_wall_s, 1e-12)),
        "sim_hours_per_sec": float(B * (t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }


def solve_numba_batch_rk45_prange(
    batch_dict: Dict[str, Any],
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_step: float = 14.0,
    warmup: bool = True,
) -> Dict[str, Any]:
    """
    Solve `B` transient scenarios in parallel across CPU threads using `@njit(parallel=True, nogil=True)`
    `numba.prange(B)` and independent per-scenario Dormand-Prince RK45 adaptive stepping.
    """
    B = int(batch_dict["batch_size"])
    N = int(batch_dict["n_nodes"])
    t_end = float(batch_dict["t_end"])
    dt_out = float(batch_dict["dt_out"])
    t_eval = np.ascontiguousarray(
        batch_dict.get("t_eval", make_output_grid(t_end, dt_out)), dtype=np.float64
    )
    n_out = t_eval.shape[0]
    dx = float(batch_dict["dx"])
    kc = float(batch_dict["kc_multiplier"])

    compile_warmup_s = 0.0
    if warmup and "numba_batch_rk45" not in _WARMED_KERNELS:
        t_end_w = min(float(max_step), t_end)
        t_warm = np.array([0.0, t_end_w], dtype=np.float64)
        P_w = np.empty((1, 2, N), dtype=np.float64)
        m_w = np.empty((1, 2, N - 1), dtype=np.float64)
        st_w = np.empty(1, dtype=np.int64)
        ev_w = np.empty(1, dtype=np.int64)
        rj_w = np.empty(1, dtype=np.int64)
        tw0 = time.perf_counter()
        _batch_rk45_prange_kernel(
            batch_dict["P_init"][:1],
            batch_dict["m_init"][:1],
            t_warm,
            t_end_w,
            float(rtol),
            float(atol),
            float(max_step),
            _RK45_P,
            N,
            float(batch_dict["area"]),
            float(batch_dict["diameter"]),
            dx,
            float(batch_dict["eps_D"]),
            kc,
            float(batch_dict.get("g", GRAVITY)),
            batch_dict["dz"],
            batch_dict["f_shape"],
            batch_dict["schedule_t"],
            batch_dict["m_in_sched"][:1],
            batch_dict["m_out_sched"][:1],
            batch_dict["T_in_sched"][:1],
            batch_dict["T_out_sched"][:1],
            float(batch_dict["P_min"]),
            float(batch_dict["dP"]),
            int(batch_dict["nP"]),
            float(batch_dict["T_min"]),
            float(batch_dict["dT"]),
            int(batch_dict["nT"]),
            batch_dict["rho_grid"],
            batch_dict["drho_dp_grid"],
            batch_dict["mu_grid"],
            P_w,
            m_w,
            st_w,
            ev_w,
            rj_w,
        )
        compile_warmup_s = time.perf_counter() - tw0
        _WARMED_KERNELS.add("numba_batch_rk45")
        _FIRST_JIT_COMPILE_S["numba_batch_rk45"] = compile_warmup_s

    P_out = np.empty((B, n_out, N), dtype=np.float64)
    m_out = np.empty((B, n_out, N - 1), dtype=np.float64)
    steps_arr = np.empty(B, dtype=np.int64)
    evals_arr = np.empty(B, dtype=np.int64)
    rej_arr = np.empty(B, dtype=np.int64)

    t0 = time.perf_counter()
    _batch_rk45_prange_kernel(
        batch_dict["P_init"],
        batch_dict["m_init"],
        t_eval,
        t_end,
        float(rtol),
        float(atol),
        float(max_step),
        _RK45_P,
        N,
        float(batch_dict["area"]),
        float(batch_dict["diameter"]),
        dx,
        float(batch_dict["eps_D"]),
        kc,
        float(batch_dict.get("g", GRAVITY)),
        batch_dict["dz"],
        batch_dict["f_shape"],
        batch_dict["schedule_t"],
        batch_dict["m_in_sched"],
        batch_dict["m_out_sched"],
        batch_dict["T_in_sched"],
        batch_dict["T_out_sched"],
        float(batch_dict["P_min"]),
        float(batch_dict["dP"]),
        int(batch_dict["nP"]),
        float(batch_dict["T_min"]),
        float(batch_dict["dT"]),
        int(batch_dict["nT"]),
        batch_dict["rho_grid"],
        batch_dict["drho_dp_grid"],
        batch_dict["mu_grid"],
        P_out,
        m_out,
        steps_arr,
        evals_arr,
        rej_arr,
    )
    solve_wall_s = time.perf_counter() - t0

    return {
        "method": "Numba_Batch_RK45_prange",
        "backend": "numba_prange",
        "integrator": "rk45",
        "batch_size": B,
        "rtol": float(rtol),
        "atol": float(atol),
        "max_step": float(max_step),
        "times": t_eval,
        "P": P_out,
        "m": m_out,
        "P_final": P_out[:, -1, :],
        "m_final": m_out[:, -1, :],
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "first_jit_compile_s": float(_FIRST_JIT_COMPILE_S.get("numba_batch_rk45", 0.0)),
        "n_steps": int(np.mean(steps_arr)),
        "total_rhs_evals": int(np.sum(evals_arr)),
        "mean_rhs_evals": float(np.mean(evals_arr)),
        "total_rejected": int(np.sum(rej_arr)),
        "scenarios_per_sec": float(B / max(solve_wall_s, 1e-12)),
        "sim_hours_per_sec": float(B * (t_end / 3600.0) / max(solve_wall_s, 1e-12)),
    }

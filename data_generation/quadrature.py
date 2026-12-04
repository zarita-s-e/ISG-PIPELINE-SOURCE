"""Exact piecewise 16-point Gauss-Legendre boundary quadrature & telescoping coarsening.

Implements SPEC-DG-V4.1 Section 3.1:
- Canonical base grid: dt_base = 900 s, k in {0, 1, ..., 960} (961 knots, 0..864000 s).
- Backward interval quadrature over continuous `BoundaryConditions` callables:
      u_bar_0 = u_BC(0)
      u_bar_k = (1 / (t_k - t_{k-1})) * integral_{t_{k-1}}^{t_k} u_BC(t) dt,  k >= 1
  splitting every [t_{k-1}, t_k] at all internal event breakpoints t_bp in (t_{k-1}, t_k)
  and applying 16-point Gauss-Legendre quadrature on each smooth sub-interval.
- Exact 4-step telescoping hourly coarsening (900 s -> 3600 s):
      u_bar_{[3600(m-1), 3600m]} = (1 / 4) * sum_{r=0}^{3} u_bar_{4m - r}
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

from numba import njit
import numpy as np

from engine.boundary_conditions import eval_boundary_over_times
from engine.data_structures import BoundaryConditions

CANONICAL_DT_BASE_S: int = 900
CANONICAL_TOTAL_DURATION_S: int = 864_000
CANONICAL_N_STEPS: int = CANONICAL_TOTAL_DURATION_S // CANONICAL_DT_BASE_S  # 960
CANONICAL_N_KNOTS: int = CANONICAL_N_STEPS + 1  # 961
DEFAULT_QUADRATURE_ORDER: int = 16

_GL_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def get_gauss_legendre_rule(order: int = DEFAULT_QUADRATURE_ORDER) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached (nodes, weights) on [-1, 1] for Gauss-Legendre quadrature."""
    n = int(order)
    if n < 1:
        raise ValueError(f"Quadrature order must be >= 1, got {order}")
    cached = _GL_CACHE.get(n)
    if cached is None:
        nodes, weights = np.polynomial.legendre.leggauss(n)
        cached = (
            np.ascontiguousarray(nodes, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
        )
        _GL_CACHE[n] = cached
    return cached


def canonical_base_grid(
    total_duration_s: int = CANONICAL_TOTAL_DURATION_S,
    dt_base_s: int = CANONICAL_DT_BASE_S,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact integer `(step_idx [int16], t_s [int32])` for the canonical Phase-1 grid."""
    if dt_base_s <= 0 or total_duration_s <= 0:
        raise ValueError(
            f"total_duration_s ({total_duration_s}) and dt_base_s ({dt_base_s}) must be positive."
        )
    if total_duration_s % dt_base_s != 0:
        raise ValueError(
            f"total_duration_s ({total_duration_s}) must be an integer multiple of dt_base_s ({dt_base_s})."
        )
    n_steps = int(total_duration_s // dt_base_s)
    step_idx = np.arange(0, n_steps + 1, dtype=np.int16)
    t_s = (step_idx.astype(np.int32) * np.int32(dt_base_s)).astype(np.int32)
    return step_idx, t_s


def _clean_sorted_breakpoints(
    breakpoints_s: Optional[Iterable[float]],
    tol: float = 1.0e-12,
) -> np.ndarray:
    """Sort, filter finite, and deduplicate breakpoint timestamps [s]."""
    if breakpoints_s is None:
        return np.empty(0, dtype=np.float64)
    arr = np.asarray(list(breakpoints_s), dtype=np.float64).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    arr.sort()
    if arr.size == 1:
        return arr
    keep = np.concatenate([[True], np.diff(arr) > tol])
    return np.ascontiguousarray(arr[keep], dtype=np.float64)


@njit(cache=True)
def _build_subintervals_kernel(
    times_s: np.ndarray,
    bp: np.ndarray,
    lo_idx: np.ndarray,
    hi_idx: np.ndarray,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """JIT-compiled sub-interval splitter over [times_s[k], times_s[k+1]] and breakpoints `bp`."""
    n_intervals = times_s.size - 1
    max_sub = n_intervals + bp.size + 1
    a_out = np.empty(max_sub, dtype=np.float64)
    b_out = np.empty(max_sub, dtype=np.float64)
    owner_out = np.empty(max_sub, dtype=np.int64)
    pos = 0
    for k in range(n_intervals):
        t0 = times_s[k]
        t1 = times_s[k + 1]
        i0 = lo_idx[k]
        i1 = hi_idx[k]
        if i1 <= i0:
            a_out[pos] = t0
            b_out[pos] = t1
            owner_out[pos] = k
            pos += 1
        else:
            prev = t0
            for j in range(i0, i1):
                cur = bp[j]
                if cur > prev + tol:
                    a_out[pos] = prev
                    b_out[pos] = cur
                    owner_out[pos] = k
                    pos += 1
                    prev = cur
            if t1 > prev + tol:
                a_out[pos] = prev
                b_out[pos] = t1
                owner_out[pos] = k
                pos += 1
    return a_out[:pos], b_out[:pos], owner_out[:pos]


def _build_subintervals(
    times_s: np.ndarray,
    bp: np.ndarray,
    tol: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split every [times_s[k-1], times_s[k]] at internal breakpoints in `bp`.

    Returns
    -------
    a_arr : np.ndarray
        Sub-interval left endpoints [s], shape (S,).
    b_arr : np.ndarray
        Sub-interval right endpoints [s], shape (S,).
    interval_idx : np.ndarray
        Owning 0-based interval index `k - 1` (in 0..M-2) for each sub-interval, shape (S,).
    """
    n_intervals = times_s.size - 1
    if bp.size == 0:
        return (
            np.ascontiguousarray(times_s[:-1], dtype=np.float64),
            np.ascontiguousarray(times_s[1:], dtype=np.float64),
            np.arange(n_intervals, dtype=np.int64),
        )

    t_c = np.ascontiguousarray(times_s, dtype=np.float64)
    bp_c = np.ascontiguousarray(bp, dtype=np.float64)
    lo_idx = np.searchsorted(bp_c, t_c[:-1] + tol, side="right").astype(np.int64)
    hi_idx = np.searchsorted(bp_c, t_c[1:] - tol, side="left").astype(np.int64)

    if not np.any(hi_idx > lo_idx):
        return (
            np.ascontiguousarray(t_c[:-1], dtype=np.float64),
            np.ascontiguousarray(t_c[1:], dtype=np.float64),
            np.arange(n_intervals, dtype=np.int64),
        )

    return _build_subintervals_kernel(t_c, bp_c, lo_idx, hi_idx, float(tol))


def integrate_piecewise_gl16(
    func: Callable[[Any], Any],
    t_start: float,
    t_end: float,
    breakpoints_s: Optional[Iterable[float]] = None,
    order: int = DEFAULT_QUADRATURE_ORDER,
) -> float:
    """Compute integral_{t_start}^{t_end} func(t) dt via piecewise Gauss-Legendre quadrature.

    Splits `[t_start, t_end]` at every internal breakpoint `t_bp` strictly inside
    `(t_start, t_end)` and integrates each smooth sub-interval with `order`-point
    Gauss-Legendre nodes (strictly interior to each sub-interval, so step jumps at
    breakpoints are integrated cleanly to machine precision).
    """
    ts = float(t_start)
    te = float(t_end)
    if ts == te:
        return 0.0
    sign = 1.0
    if te < ts:
        ts, te = te, ts
        sign = -1.0

    bp = _clean_sorted_breakpoints(breakpoints_s)
    a_arr, b_arr, _ = _build_subintervals(np.array([ts, te], dtype=np.float64), bp)
    gl_x, gl_w = get_gauss_legendre_rule(order)

    mid = 0.5 * (a_arr + b_arr)
    half = 0.5 * (b_arr - a_arr)
    t_eval = mid[:, None] + half[:, None] * gl_x[None, :]  # (S, order)
    vals = eval_boundary_over_times(func, t_eval.ravel()).reshape(a_arr.size, gl_x.size)
    sub_integrals = half * (vals @ gl_w)
    return float(sign * np.sum(sub_integrals))


def compute_backward_interval_quadrature(
    func: Callable[[Any], Any],
    times_s: Sequence[float] | np.ndarray,
    breakpoints_s: Optional[Iterable[float]] = None,
    order: int = DEFAULT_QUADRATURE_ORDER,
) -> np.ndarray:
    """Compute exact backward interval averages over `times_s` using piecewise GL-16.

    - At `k = 0`: `u_bar[0] = func(times_s[0])`
    - For `k >= 1`: `u_bar[k] = (1 / (t_k - t_{k-1})) * integral_{t_{k-1}}^{t_k} func(t) dt`,
      splitting `[t_{k-1}, t_k]` at all internal `breakpoints_s`.

    Evaluates `func` in a single vectorized pass over all quadrature points.
    """
    t_arr = np.asarray(times_s, dtype=np.float64).ravel()
    if t_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if t_arr.size > 1 and np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("times_s must be strictly increasing.")

    out = np.empty(t_arr.size, dtype=np.float64)
    out[0] = float(eval_boundary_over_times(func, np.array([t_arr[0]], dtype=np.float64))[0])
    if t_arr.size == 1:
        return out

    bp = _clean_sorted_breakpoints(breakpoints_s)
    a_arr, b_arr, owner_idx = _build_subintervals(t_arr, bp)
    gl_x, gl_w = get_gauss_legendre_rule(order)

    mid = 0.5 * (a_arr + b_arr)
    half = 0.5 * (b_arr - a_arr)
    t_eval = mid[:, None] + half[:, None] * gl_x[None, :]  # (S, order)
    vals = eval_boundary_over_times(func, t_eval.ravel()).reshape(a_arr.size, gl_x.size)
    sub_integrals = half * (vals @ gl_w)

    interval_integrals = np.zeros(t_arr.size - 1, dtype=np.float64)
    np.add.at(interval_integrals, owner_idx, sub_integrals)
    dt_intervals = np.diff(t_arr)
    out[1:] = interval_integrals / dt_intervals
    return out


@njit(cache=True)
def _bdf_endpoint_quad_kernel(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    owner_idx: np.ndarray,
    seg_idx: np.ndarray,
    orders: np.ndarray,
    t_shifts: np.ndarray,
    denoms: np.ndarray,
    D_in: np.ndarray,
    D_out: np.ndarray,
    gl_x: np.ndarray,
    gl_w: np.ndarray,
    n_intervals: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """JIT-compiled GL quadrature over packed BdfDenseOutput endpoint rows (0 and N-1)."""
    int_in = np.zeros(n_intervals, dtype=np.float64)
    int_out = np.zeros(n_intervals, dtype=np.float64)
    n_sub = a_arr.size
    Q = gl_x.size

    for s in range(n_sub):
        mid = 0.5 * (a_arr[s] + b_arr[s])
        half = 0.5 * (b_arr[s] - a_arr[s])
        seg = seg_idx[s]
        ord_k = orders[seg]
        acc_in = 0.0
        acc_out = 0.0

        for q in range(Q):
            tq = mid + half * gl_x[q]
            v_in = D_in[seg, 0]
            v_out = D_out[seg, 0]
            prod = 1.0
            for r in range(ord_k):
                prod *= (tq - t_shifts[seg, r]) / denoms[seg, r]
                v_in += D_in[seg, r + 1] * prod
                v_out += D_out[seg, r + 1] * prod
            wq = gl_w[q]
            acc_in += wq * v_in
            acc_out += wq * v_out

        k_int = owner_idx[s]
        scale = half * 1.0e-5
        int_in[k_int] += scale * acc_in
        int_out[k_int] += scale * acc_out

    return int_in, int_out


@njit(cache=True)
def _radau_endpoint_quad_kernel(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    owner_idx: np.ndarray,
    seg_idx: np.ndarray,
    t_olds: np.ndarray,
    hs: np.ndarray,
    y_old_in: np.ndarray,
    y_old_out: np.ndarray,
    Q_in: np.ndarray,
    Q_out: np.ndarray,
    gl_x: np.ndarray,
    gl_w: np.ndarray,
    n_intervals: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """JIT-compiled GL quadrature over packed RadauDenseOutput endpoint rows (0 and N-1)."""
    int_in = np.zeros(n_intervals, dtype=np.float64)
    int_out = np.zeros(n_intervals, dtype=np.float64)
    n_sub = a_arr.size
    Q_n = gl_x.size
    n_col = Q_in.shape[1]

    for s in range(n_sub):
        mid = 0.5 * (a_arr[s] + b_arr[s])
        half = 0.5 * (b_arr[s] - a_arr[s])
        seg = seg_idx[s]
        t_old = t_olds[seg]
        inv_h = 1.0 / hs[seg]
        y0_in = y_old_in[seg]
        y0_out = y_old_out[seg]
        acc_in = 0.0
        acc_out = 0.0

        for q in range(Q_n):
            tq = mid + half * gl_x[q]
            x = (tq - t_old) * inv_h
            xp = x
            v_in = y0_in
            v_out = y0_out
            for r in range(n_col):
                v_in += Q_in[seg, r] * xp
                v_out += Q_out[seg, r] * xp
                xp *= x
            wq = gl_w[q]
            acc_in += wq * v_in
            acc_out += wq * v_out

        k_int = owner_idx[s]
        scale = half * 1.0e-5
        int_in[k_int] += scale * acc_in
        int_out[k_int] += scale * acc_out

    return int_in, int_out


def compute_bdf_endpoint_pressure_quadratures(
    sol: Any,
    times_s: Sequence[float] | np.ndarray,
    n_nodes: int,
    breakpoints_s: Optional[Iterable[float]] = None,
    order: int = DEFAULT_QUADRATURE_ORDER,
    *,
    t_steady_end_s: float = 0.0,
    p_in_steady_bar: Optional[float] = None,
    p_out_steady_bar: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact backward interval averages `(P_in_quad_bar, P_out_quad_bar)` from `sol.sol`.

    Splits each `[t_{k-1}, t_k]` at all internal adaptive ODE step knots `sol.t` AND
    `breakpoints_s`, then evaluates ONLY the endpoint rows `(0, n_nodes - 1)` of each
    `BdfDenseOutput` / `RadauDenseOutput` polynomial inside a compiled Numba kernel (<0.5 ms).

    When `t_steady_end_s > 0`, knots with `t_k <= t_steady_end_s` are populated directly
    from the exact constant steady state `(p_in_steady_bar, p_out_steady_bar)` so ODE
    integration starting at `t_steady_end_s` never straddles the prefix boundary.
    """
    t_arr = np.asarray(times_s, dtype=np.float64).ravel()
    if t_arr.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    ode_sol = getattr(sol, "sol", None)
    if ode_sol is None:
        raise ValueError("Solution object must have dense_output=True (`sol.sol` is None).")

    p_in_bar = np.empty(t_arr.size, dtype=np.float64)
    p_out_bar = np.empty(t_arr.size, dtype=np.float64)

    t_steady = float(t_steady_end_s)
    if t_steady > float(t_arr[0]) + 1.0e-9:
        idx_split = int(np.searchsorted(t_arr, t_steady + 1.0e-9, side="right")) - 1
        idx_split = max(0, min(idx_split, t_arr.size - 1))
        if p_in_steady_bar is None or p_out_steady_bar is None:
            y_init = ode_sol(float(ode_sol.t_min))
            p_in_s = float(y_init[0]) * 1.0e-5
            p_out_s = float(y_init[n_nodes - 1]) * 1.0e-5
        else:
            p_in_s = float(p_in_steady_bar)
            p_out_s = float(p_out_steady_bar)
        p_in_bar[: idx_split + 1] = p_in_s
        p_out_bar[: idx_split + 1] = p_out_s
        if idx_split >= t_arr.size - 1:
            return p_in_bar, p_out_bar
        t_dyn = t_arr[idx_split:]
        pin_dyn, pout_dyn = compute_bdf_endpoint_pressure_quadratures(
            sol,
            t_dyn,
            n_nodes,
            breakpoints_s=breakpoints_s,
            order=order,
            t_steady_end_s=0.0,
        )
        p_in_bar[idx_split + 1 :] = pin_dyn[1:]
        p_out_bar[idx_split + 1 :] = pout_dyn[1:]
        return p_in_bar, p_out_bar

    all_bp = list(np.asarray(sol.t, dtype=np.float64).ravel())
    if breakpoints_s is not None:
        all_bp.extend(breakpoints_s)
    bp = _clean_sorted_breakpoints(all_bp)

    y0 = ode_sol(float(t_arr[0]))
    p_in_bar[0] = float(y0[0]) * 1.0e-5
    p_out_bar[0] = float(y0[n_nodes - 1]) * 1.0e-5
    if t_arr.size == 1:
        return p_in_bar, p_out_bar

    a_arr, b_arr, owner_idx = _build_subintervals(t_arr, bp)
    gl_x, gl_w = get_gauss_legendre_rule(order)

    mid = 0.5 * (a_arr + b_arr)
    ts_sol = np.asarray(ode_sol.ts, dtype=np.float64)
    interpolants = ode_sol.interpolants
    n_seg = len(interpolants)
    seg_idx = np.clip(np.searchsorted(ts_sol, mid, side="right") - 1, 0, n_seg - 1).astype(np.int64)

    is_bdf = n_seg > 0 and all(
        hasattr(itp, "D") and hasattr(itp, "t_shift") and hasattr(itp, "denom")
        for itp in interpolants
    )
    is_radau = (not is_bdf) and n_seg > 0 and all(
        hasattr(itp, "Q") and hasattr(itp, "y_old") and hasattr(itp, "h")
        for itp in interpolants
    )
    if is_bdf:
        max_ord = max(int(itp.order) for itp in interpolants)
        orders = np.empty(n_seg, dtype=np.int64)
        t_shifts = np.zeros((n_seg, max_ord), dtype=np.float64)
        denoms = np.ones((n_seg, max_ord), dtype=np.float64)
        D_in = np.zeros((n_seg, max_ord + 1), dtype=np.float64)
        D_out = np.zeros((n_seg, max_ord + 1), dtype=np.float64)
        last_idx = n_nodes - 1
        for s_i, itp in enumerate(interpolants):
            ok = int(itp.order)
            orders[s_i] = ok
            t_shifts[s_i, :ok] = itp.t_shift
            denoms[s_i, :ok] = itp.denom
            D_in[s_i, : ok + 1] = itp.D[: ok + 1, 0]
            D_out[s_i, : ok + 1] = itp.D[: ok + 1, last_idx]

        int_in, int_out = _bdf_endpoint_quad_kernel(
            a_arr,
            b_arr,
            owner_idx,
            seg_idx,
            orders,
            t_shifts,
            denoms,
            D_in,
            D_out,
            gl_x,
            gl_w,
            t_arr.size - 1,
        )
    elif is_radau:
        n_col = int(interpolants[0].Q.shape[1])
        t_olds = np.empty(n_seg, dtype=np.float64)
        hs = np.empty(n_seg, dtype=np.float64)
        y_old_in = np.empty(n_seg, dtype=np.float64)
        y_old_out = np.empty(n_seg, dtype=np.float64)
        Q_in = np.empty((n_seg, n_col), dtype=np.float64)
        Q_out = np.empty((n_seg, n_col), dtype=np.float64)
        last_idx = n_nodes - 1
        for s_i, itp in enumerate(interpolants):
            t_olds[s_i] = float(itp.t_old)
            hs[s_i] = float(itp.h)
            y_old_in[s_i] = float(itp.y_old[0])
            y_old_out[s_i] = float(itp.y_old[last_idx])
            Q_in[s_i, :] = itp.Q[0, :]
            Q_out[s_i, :] = itp.Q[last_idx, :]

        int_in, int_out = _radau_endpoint_quad_kernel(
            a_arr,
            b_arr,
            owner_idx,
            seg_idx,
            t_olds,
            hs,
            y_old_in,
            y_old_out,
            Q_in,
            Q_out,
            gl_x,
            gl_w,
            t_arr.size - 1,
        )
    else:
        half = 0.5 * (b_arr - a_arr)
        t_pts = mid[:, None] + half[:, None] * gl_x[None, :]
        y_all = ode_sol(t_pts.ravel())
        p0_vals = y_all[0].reshape(a_arr.size, gl_x.size)
        pN_vals = y_all[n_nodes - 1].reshape(a_arr.size, gl_x.size)
        h_s = half * 1.0e-5
        int_in = np.zeros(t_arr.size - 1, dtype=np.float64)
        int_out = np.zeros(t_arr.size - 1, dtype=np.float64)
        np.add.at(int_in, owner_idx, h_s * (p0_vals @ gl_w))
        np.add.at(int_out, owner_idx, h_s * (pN_vals @ gl_w))

    dt_intervals = np.diff(t_arr)
    p_in_bar[1:] = int_in / dt_intervals
    p_out_bar[1:] = int_out / dt_intervals
    return p_in_bar, p_out_bar


def compute_boundary_quadratures(
    bc: BoundaryConditions,
    times_s: Optional[Sequence[float] | np.ndarray] = None,
    breakpoints_s: Optional[Iterable[float]] = None,
    p_in_func: Optional[Callable[[Any], Any]] = None,
    p_out_func: Optional[Callable[[Any], Any]] = None,
    order: int = DEFAULT_QUADRATURE_ORDER,
) -> Dict[str, np.ndarray]:
    """Compute exact backward GL-16 interval averages for all station boundary channels."""
    if times_s is None:
        _, t_arr = canonical_base_grid()
        t_eval = t_arr.astype(np.float64)
    else:
        t_eval = np.asarray(times_s, dtype=np.float64).ravel()

    if t_eval.size == 0:
        empty = np.empty(0, dtype=np.float64)
        res = {
            "m_in_quad_kg_s": empty.copy(),
            "m_out_quad_kg_s": empty.copy(),
            "T_in_quad_K": empty.copy(),
            "T_out_quad_K": empty.copy(),
        }
        if p_in_func is not None:
            res["P_in_quad_bar"] = empty.copy()
        if p_out_func is not None:
            res["P_out_quad_bar"] = empty.copy()
        return res

    if t_eval.size > 1 and np.any(np.diff(t_eval) <= 0.0):
        raise ValueError("times_s must be strictly increasing.")

    bp = _clean_sorted_breakpoints(breakpoints_s)
    t0_arr = np.array([t_eval[0]], dtype=np.float64)
    if t_eval.size > 1:
        a_arr, b_arr, owner_idx = _build_subintervals(t_eval, bp)
        gl_x, gl_w = get_gauss_legendre_rule(order)
        mid = 0.5 * (a_arr + b_arr)
        half = 0.5 * (b_arr - a_arr)
        t_flat = (mid[:, None] + half[:, None] * gl_x[None, :]).ravel()
        n_sub = a_arr.size
        q_len = gl_x.size
        dt_intervals = np.diff(t_eval)
    else:
        t_flat = np.empty(0, dtype=np.float64)
        half = np.empty(0, dtype=np.float64)
        owner_idx = np.empty(0, dtype=np.int64)
        gl_w = np.empty(0, dtype=np.float64)
        n_sub = 0
        q_len = 0
        dt_intervals = np.empty(0, dtype=np.float64)

    def _eval_shared(fn: Callable[[Any], Any]) -> np.ndarray:
        out_ch = np.empty(t_eval.size, dtype=np.float64)
        out_ch[0] = float(eval_boundary_over_times(fn, t0_arr)[0])
        if t_eval.size == 1:
            return out_ch
        vals = eval_boundary_over_times(fn, t_flat).reshape(n_sub, q_len)
        sub_int = half * (vals @ gl_w)
        interval_int = np.zeros(t_eval.size - 1, dtype=np.float64)
        np.add.at(interval_int, owner_idx, sub_int)
        out_ch[1:] = interval_int / dt_intervals
        return out_ch

    out: Dict[str, np.ndarray] = {
        "m_in_quad_kg_s": _eval_shared(bc.inlet_flow_func),
        "m_out_quad_kg_s": _eval_shared(bc.outlet_flow_func),
        "T_in_quad_K": _eval_shared(bc.Tinlet_func),
        "T_out_quad_K": _eval_shared(bc.Toutlet_func),
    }
    if p_in_func is not None:
        out["P_in_quad_bar"] = _eval_shared(p_in_func)
    if p_out_func is not None:
        out["P_out_quad_bar"] = _eval_shared(p_out_func)
    return out


def coarsen_quadrature_telescoping(
    quad_base: np.ndarray,
    factor: int = 4,
    axis: int = 0,
) -> np.ndarray:
    """Exact telescoping coarsening of backward interval averages (e.g., 900 s -> 3600 s).

    For `factor = 4` and canonical 961-knot base series `quad_base`:
    - `out[0] = quad_base[0]`  (t = 0 anchor)
    - `out[m] = mean(quad_base[4m - 3 : 4m + 1])` for `m = 1 .. 240`
      matching SPEC-DG-V4.1 Eq. (3.1.3):
          u_bar_{[3600(m-1), 3600m]} = (1 / 4) * sum_{r=0}^{3} u_bar_{4m - r}
    """
    if factor < 1:
        raise ValueError(f"Coarsening factor must be >= 1, got {factor}")
    arr = np.asarray(quad_base, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("quad_base must have at least 1 dimension.")
    moved = np.moveaxis(arr, axis, 0)
    n_knots = moved.shape[0]
    if n_knots < 1:
        raise ValueError("quad_base cannot be empty.")
    if factor == 1:
        return arr.copy()
    n_intervals = n_knots - 1
    if n_intervals % factor != 0:
        raise ValueError(
            f"Number of base intervals ({n_intervals} = len - 1) must be divisible by factor ({factor})."
        )
    n_coarse = n_intervals // factor
    trailing_shape = moved.shape[1:]
    out = np.empty((n_coarse + 1,) + trailing_shape, dtype=np.float64)
    out[0] = moved[0]
    if n_coarse > 0:
        reshaped = moved[1:].reshape((n_coarse, factor) + trailing_shape)
        out[1:] = np.mean(reshaped, axis=1)
    return np.ascontiguousarray(np.moveaxis(out, 0, axis), dtype=np.float64)


def coarsen_instantaneous(
    inst_base: np.ndarray,
    factor: int = 4,
    axis: int = 0,
) -> np.ndarray:
    """Exact zero-interpolation decimation of instantaneous nodal states (`k = factor * m`)."""
    if factor < 1:
        raise ValueError(f"Coarsening factor must be >= 1, got {factor}")
    arr = np.asarray(inst_base)
    n_intervals = arr.shape[axis] - 1
    if n_intervals < 0 or n_intervals % factor != 0:
        raise ValueError(
            f"Axis {axis} length ({arr.shape[axis]}) minus 1 must be a non-negative multiple of factor ({factor})."
        )
    slc = [slice(None)] * arr.ndim
    slc[axis] = slice(None, None, factor)
    return np.ascontiguousarray(arr[tuple(slc)])

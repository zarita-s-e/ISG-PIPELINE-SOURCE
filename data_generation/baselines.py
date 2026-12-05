"""Strictly causal reference baselines for Gate C.4 scorecard (SPEC-DG-V4.1 §8 Pillar C & T-12).

Implements three physics/statistical reference floors using ZERO future pressure targets:
1. ``persistence``: P_hat_ends(tau) = P_0_ends, linear chord, constant steady inventory.
2. ``causal_steady_weymouth``: Evolves causal inventory M_hat(tau) from scheduled U_fut,
   sets m_bar(tau) = 0.5 * (m_in_sched + m_out_sched), and solves via ``scipy.optimize.brentq``
   for P_39_hat(tau) in [5.0, 110.0] bar such that upstream algebraic steady integration at
   nominal alpha_eps=1.0 and T_sched(tau) yields half-cell GERG-2008 inventory == M_hat(tau).
3. ``damped_linear_extrap``: Exponentially damped (tau_damp=6h) linear slope from the final 3h
   of X_hist, clipped to [10.0, 100.0] bar.

All predictors structurally accept ONLY SCADA-observable inputs (``X_hist``, ``P_0_ends``, ``U_fut``)
and never read ``P_ends_fut``, ``m0_eos``, or ``linepack_kg``.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from numba import njit
import numpy as np
from scipy.optimize import brentq

from engine.data_structures import DataFilesConfig, PipelineConfig
from engine.friction import DEFAULT_FALLBACK_VISCOSITY_PA_S, haaland_friction_factor
from engine.properties import _pchip_model, load_elevation_profile

from .modal import compute_endpoint_chord
from .observation import validate_model_input_keys
from .prepare_ml import WINDOW_CLASSES, load_shard_arrays


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SIM_CONFIG_PATH = _REPO_ROOT / "configs" / "simulation_config.json"
_G_ACCEL: float = 9.80665
_BRENTQ_BOUNDS_BAR: Tuple[float, float] = (5.0, 110.0)


@njit(cache=True)
def _bilinear_scalar(
    p_val: float,
    t_val: float,
    grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
) -> float:
    P_max = P_min + (nP - 1) * dP
    T_max = T_min + (nT - 1) * dT

    if p_val <= P_min:
        p_idx = 0
        u = 0.0
    elif p_val >= P_max:
        p_idx = nP - 2
        u = 1.0
    else:
        p_float = (p_val - P_min) / dP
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
        t_float = (t_val - T_min) / dT
        t_idx = int(t_float)
        if t_idx >= nT - 1:
            t_idx = nT - 2
            v = 1.0
        else:
            v = t_float - t_idx

    v00 = grid[p_idx, t_idx]
    v10 = grid[p_idx + 1, t_idx]
    v01 = grid[p_idx, t_idx + 1]
    v11 = grid[p_idx + 1, t_idx + 1]
    return (
        (1.0 - u) * (1.0 - v) * v00
        + u * (1.0 - v) * v10
        + (1.0 - u) * v * v01
        + u * v * v11
    )


@njit(cache=True)
def _upstream_steady_march_jit(
    p_out_Pa: float,
    m_bar: float,
    T_in_K: float,
    T_out_K: float,
    pchip_shape: np.ndarray,
    dz_array: np.ndarray,
    node_volumes: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    g: float,
    rho_grid: np.ndarray,
    visc_grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    mu_fallback: float,
) -> Tuple[np.ndarray, float]:
    """Upstream algebraic steady integration from P_39 -> P_0 + half-cell GERG-2008 inventory.

    Exact algebraic inverse of ``engine/steady_state.py`` fixed-point momentum marching.
    """
    N = pchip_shape.shape[0]
    p_nodes = np.empty(N, dtype=np.float64)
    T_nodes = np.empty(N, dtype=np.float64)
    dT_ends = T_out_K - T_in_K
    for i in range(N):
        T_nodes[i] = T_in_K + pchip_shape[i] * dT_ends

    p_nodes[N - 1] = p_out_Pa
    abs_m = abs(m_bar)

    for i in range(N - 2, -1, -1):
        p_next = p_nodes[i + 1]
        T_avg = 0.5 * (T_nodes[i] + T_nodes[i + 1])
        dz_i = dz_array[i]
        p_avg_guess = p_next
        p_prev = p_next

        for _ in range(4):
            p_lookup = p_avg_guess if p_avg_guess > 1.0e5 else 1.0e5
            rho_avg = _bilinear_scalar(
                p_lookup, T_avg, rho_grid, P_min, dP, nP, T_min, dT, nT
            )
            if rho_avg <= 1.0e-6 or not np.isfinite(rho_avg):
                rho_avg = 1.0e-6
            mu_raw = _bilinear_scalar(
                p_lookup, T_avg, visc_grid, P_min, dP, nP, T_min, dT, nT
            )
            mu_safe = mu_raw if (np.isfinite(mu_raw) and mu_raw > 0.0) else mu_fallback
            Re = abs_m * D / (A * mu_safe)
            f = haaland_friction_factor(Re, eps_D)

            v = m_bar / (rho_avg * A)
            dp_fric_fwd = -(f / (2.0 * D)) * rho_avg * v * abs(v) * dx
            dp_grav_fwd = -rho_avg * g * dz_i
            p_prev = p_next - dp_fric_fwd - dp_grav_fwd
            p_avg_guess = 0.5 * (p_prev + p_next)

        p_nodes[i] = p_prev

    m_eos = 0.0
    for i in range(N):
        p_lookup = p_nodes[i] if p_nodes[i] > 1.0e5 else 1.0e5
        rho_i = _bilinear_scalar(
            p_lookup, T_nodes[i], rho_grid, P_min, dP, nP, T_min, dT, nT
        )
        m_eos += node_volumes[i] * rho_i

    return p_nodes, m_eos


@njit(cache=True)
def _downstream_steady_march_jit(
    p_in_Pa: float,
    m_bar: float,
    T_in_K: float,
    T_out_K: float,
    pchip_shape: np.ndarray,
    dz_array: np.ndarray,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    g: float,
    rho_grid: np.ndarray,
    visc_grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    mu_fallback: float,
) -> np.ndarray:
    """Downstream algebraic steady march from P_0 -> P_39 (matches engine/steady_state.py)."""
    N = pchip_shape.shape[0]
    p_nodes = np.empty(N, dtype=np.float64)
    T_nodes = np.empty(N, dtype=np.float64)
    dT_ends = T_out_K - T_in_K
    for i in range(N):
        T_nodes[i] = T_in_K + pchip_shape[i] * dT_ends

    p_nodes[0] = p_in_Pa
    abs_m = abs(m_bar)

    for i in range(1, N):
        p_prev = p_nodes[i - 1]
        T_avg = 0.5 * (T_nodes[i - 1] + T_nodes[i])
        dz_i = dz_array[i - 1]
        p_avg_guess = p_prev
        p_curr = p_prev

        for _ in range(4):
            p_lookup = p_avg_guess if p_avg_guess > 1.0e5 else 1.0e5
            rho_avg = _bilinear_scalar(
                p_lookup, T_avg, rho_grid, P_min, dP, nP, T_min, dT, nT
            )
            if rho_avg <= 1.0e-6 or not np.isfinite(rho_avg):
                rho_avg = 1.0e-6
            mu_raw = _bilinear_scalar(
                p_lookup, T_avg, visc_grid, P_min, dP, nP, T_min, dT, nT
            )
            mu_safe = mu_raw if (np.isfinite(mu_raw) and mu_raw > 0.0) else mu_fallback
            Re = abs_m * D / (A * mu_safe)
            f = haaland_friction_factor(Re, eps_D)

            v = m_bar / (rho_avg * A)
            dp_fric_fwd = -(f / (2.0 * D)) * rho_avg * v * abs(v) * dx
            dp_grav_fwd = -rho_avg * g * dz_i
            p_curr = p_prev + dp_fric_fwd + dp_grav_fwd
            p_avg_guess = 0.5 * (p_prev + p_curr)

        p_nodes[i] = p_curr

    return p_nodes


@njit(cache=True)
def _inventory_for_profile_jit(
    p_nodes_Pa: np.ndarray,
    T_in_K: float,
    T_out_K: float,
    pchip_shape: np.ndarray,
    node_volumes: np.ndarray,
    rho_grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
) -> float:
    N = p_nodes_Pa.shape[0]
    dT_ends = T_out_K - T_in_K
    m_eos = 0.0
    for i in range(N):
        T_i = T_in_K + pchip_shape[i] * dT_ends
        p_lookup = p_nodes_Pa[i] if p_nodes_Pa[i] > 1.0e5 else 1.0e5
        rho_i = _bilinear_scalar(p_lookup, T_i, rho_grid, P_min, dP, nP, T_min, dT, nT)
        m_eos += node_volumes[i] * rho_i
    return m_eos


class BaselinePhysicsContext:
    """Cached nominal engine/ v4 geometry & GERG-2008 PVT context (alpha_eps=1.0, k_c=1.0)."""

    def __init__(self, sim_config_path: Optional[Union[str, Path]] = None) -> None:
        cfg_path = Path(sim_config_path) if sim_config_path is not None else _DEFAULT_SIM_CONFIG_PATH
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.length: float = float(raw.get("length", 450085.0))
        self.diameter: float = float(raw["diameter"])
        self.roughness: float = float(raw["roughness"])
        self.n_nodes: int = int(raw.get("n_nodes", 40))

        pvt_path = Path(raw["pvt_file"])
        if not pvt_path.is_absolute():
            pvt_path = _REPO_ROOT / pvt_path
        elev_path = Path(raw["elevation_file"])
        if not elev_path.is_absolute():
            elev_path = _REPO_ROOT / elev_path

        pipe_cfg = PipelineConfig(
            length=self.length,
            diameter=self.diameter,
            roughness=self.roughness,
            elevation_change=0.0,
            n_nodes=self.n_nodes,
        )
        data_files = DataFilesConfig(
            pvt_lookup_file=str(pvt_path),
            elevation_file=str(elev_path),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            dz_array = load_elevation_profile(data_files, pipe_cfg)
        pipe_cfg.dz_array = dz_array

        self.A: float = float(pipe_cfg.area)
        self.D: float = float(pipe_cfg.diameter)
        self.dx: float = float(pipe_cfg.dx)
        self.eps_D: float = float(self.roughness / self.diameter)  # alpha_eps = 1.0
        self.g: float = _G_ACCEL
        self.dz_array: np.ndarray = np.ascontiguousarray(dz_array, dtype=np.float64)
        self.node_volumes: np.ndarray = np.ascontiguousarray(pipe_cfg.node_volumes, dtype=np.float64)
        self.x_nodes: np.ndarray = np.linspace(0.0, self.length, self.n_nodes, dtype=np.float64)
        s_nodes = self.x_nodes / self.length
        self.pchip_shape: np.ndarray = np.ascontiguousarray(_pchip_model(s_nodes), dtype=np.float64)

        with np.load(pvt_path, allow_pickle=True) as pvt:
            P_grid = np.asarray(pvt["P_grid"], dtype=np.float64)
            T_grid = np.asarray(pvt["T_grid"], dtype=np.float64)
            self.rho_grid = np.ascontiguousarray(pvt["rho_grid"], dtype=np.float64)
            self.visc_grid = np.ascontiguousarray(pvt["viscosity_grid"], dtype=np.float64)

        self.P_min: float = float(P_grid[0])
        self.dP: float = float(P_grid[1] - P_grid[0])
        self.nP: int = int(len(P_grid))
        self.T_min: float = float(T_grid[0])
        self.dT: float = float(T_grid[1] - T_grid[0])
        self.nT: int = int(len(T_grid))
        self.mu_fallback: float = float(DEFAULT_FALLBACK_VISCOSITY_PA_S)

    def upstream_steady_profile_and_inventory(
        self,
        p_out_bar: float,
        m_bar: float,
        T_in_K: float,
        T_out_K: float,
    ) -> Tuple[np.ndarray, float]:
        """Return (P_nodes_bar [40], M_eos_kg) by upstream marching from p_out_bar at alpha_eps=1.0."""
        p_nodes_Pa, m_eos = _upstream_steady_march_jit(
            float(p_out_bar) * 1.0e5,
            float(m_bar),
            float(T_in_K),
            float(T_out_K),
            self.pchip_shape,
            self.dz_array,
            self.node_volumes,
            self.A,
            self.D,
            self.dx,
            self.eps_D,
            self.g,
            self.rho_grid,
            self.visc_grid,
            self.P_min,
            self.dP,
            self.nP,
            self.T_min,
            self.dT,
            self.nT,
            self.mu_fallback,
        )
        return p_nodes_Pa * 1.0e-5, float(m_eos)

    def estimate_initial_steady_inventory(
        self,
        p_in_bar: float,
        p_out_bar: float,
        m_bar: float,
        T_in_K: float,
        T_out_K: float,
    ) -> float:
        """Causal M_hat(0) estimate from SCADA observables at t0 (zero unmeasured state access).

        Averages upstream steady march anchored at P_out(t0) and downstream steady march
        anchored at P_in(t0) so both observed endpoints inform the initial inventory while
        reproducing exact GERG-2008 steady inventory at alpha_eps=1.0.
        """
        p_up_Pa, m_up = _upstream_steady_march_jit(
            float(p_out_bar) * 1.0e5,
            float(m_bar),
            float(T_in_K),
            float(T_out_K),
            self.pchip_shape,
            self.dz_array,
            self.node_volumes,
            self.A,
            self.D,
            self.dx,
            self.eps_D,
            self.g,
            self.rho_grid,
            self.visc_grid,
            self.P_min,
            self.dP,
            self.nP,
            self.T_min,
            self.dT,
            self.nT,
            self.mu_fallback,
        )
        p_dn_Pa = _downstream_steady_march_jit(
            float(p_in_bar) * 1.0e5,
            float(m_bar),
            float(T_in_K),
            float(T_out_K),
            self.pchip_shape,
            self.dz_array,
            self.A,
            self.D,
            self.dx,
            self.eps_D,
            self.g,
            self.rho_grid,
            self.visc_grid,
            self.P_min,
            self.dP,
            self.nP,
            self.T_min,
            self.dT,
            self.nT,
            self.mu_fallback,
        )
        if np.all(np.isfinite(p_dn_Pa)) and float(np.min(p_dn_Pa)) >= 2.0e5:
            p_avg_Pa = 0.5 * (p_up_Pa + p_dn_Pa)
            return float(
                _inventory_for_profile_jit(
                    p_avg_Pa,
                    float(T_in_K),
                    float(T_out_K),
                    self.pchip_shape,
                    self.node_volumes,
                    self.rho_grid,
                    self.P_min,
                    self.dP,
                    self.nP,
                    self.T_min,
                    self.dT,
                    self.nT,
                )
            )
        return float(m_up)

    def solve_p_ends_for_inventory(
        self,
        M_target_kg: float,
        m_bar: float,
        T_in_K: float,
        T_out_K: float,
        bounds_bar: Tuple[float, float] = _BRENTQ_BOUNDS_BAR,
    ) -> Tuple[float, float]:
        """Solve via `brentq` for P_39_hat in [5.0, 110.0] bar matching M_target_kg."""
        p_lo, p_hi = float(bounds_bar[0]), float(bounds_bar[1])

        def _resid(p_out_bar: float) -> float:
            _, m_eos = _upstream_steady_march_jit(
                p_out_bar * 1.0e5,
                float(m_bar),
                float(T_in_K),
                float(T_out_K),
                self.pchip_shape,
                self.dz_array,
                self.node_volumes,
                self.A,
                self.D,
                self.dx,
                self.eps_D,
                self.g,
                self.rho_grid,
                self.visc_grid,
                self.P_min,
                self.dP,
                self.nP,
                self.T_min,
                self.dT,
                self.nT,
                self.mu_fallback,
            )
            return m_eos - float(M_target_kg)

        f_lo = _resid(p_lo)
        if f_lo >= 0.0:
            p_out_sol = p_lo
        else:
            f_hi = _resid(p_hi)
            if f_hi <= 0.0:
                p_out_sol = p_hi
            else:
                p_out_sol = float(brentq(_resid, p_lo, p_hi, xtol=1.0e-5, rtol=1.0e-6, maxiter=100))

        p_nodes_bar, _ = self.upstream_steady_profile_and_inventory(
            p_out_sol, m_bar, T_in_K, T_out_K
        )
        return float(p_nodes_bar[0]), float(p_nodes_bar[-1])


_DEFAULT_PHYSICS_CTX: Optional[BaselinePhysicsContext] = None


def get_baseline_physics_context(
    sim_config_path: Optional[Union[str, Path]] = None,
) -> BaselinePhysicsContext:
    """Return cached nominal engine/ v4 physics context for causal baselines."""
    global _DEFAULT_PHYSICS_CTX
    if sim_config_path is not None:
        return BaselinePhysicsContext(sim_config_path)
    if _DEFAULT_PHYSICS_CTX is None:
        _DEFAULT_PHYSICS_CTX = BaselinePhysicsContext()
    return _DEFAULT_PHYSICS_CTX


def predict_persistence(
    X_hist: np.ndarray,
    P_0_ends: np.ndarray,
    U_fut: np.ndarray,
    *,
    physics: Optional[BaselinePhysicsContext] = None,
    cadence_s: float = 3600.0,
) -> Dict[str, np.ndarray]:
    """Baseline 1 (`persistence`): P_hat_ends = P_0_ends, linear chord, constant steady M_hat."""
    del cadence_s  # unused for persistence
    validate_model_input_keys({"X_hist": X_hist, "P_0_ends": P_0_ends, "U_fut": U_fut})

    x_h = np.asarray(X_hist, dtype=np.float64)
    p0 = np.asarray(P_0_ends, dtype=np.float64)
    u_f = np.asarray(U_fut, dtype=np.float64)
    n_win = p0.shape[0]
    L_F = u_f.shape[1]

    P_ends_hat = np.broadcast_to(p0[:, None, :], (n_win, L_F, 2)).copy()
    ctx = physics if physics is not None else get_baseline_physics_context()

    P_nodes_t0 = compute_endpoint_chord(p0[:, 0], p0[:, 1], n_nodes=ctx.n_nodes)
    M_hat = np.empty((n_win, L_F), dtype=np.float64)
    for w in range(n_win):
        m_bar0 = 0.5 * (float(x_h[w, -1, 1]) + float(x_h[w, -1, 4]))
        T_in0 = float(x_h[w, -1, 2])
        T_out0 = float(x_h[w, -1, 5])
        m0 = ctx.estimate_initial_steady_inventory(
            float(p0[w, 0]), float(p0[w, 1]), m_bar0, T_in0, T_out0
        )
        M_hat[w, :] = m0

    return {
        "P_ends_hat": P_ends_hat,
        "linepack_hat_kg": M_hat,
        "P_chord_t0_bar": P_nodes_t0,
    }


def predict_causal_steady_weymouth(
    X_hist: np.ndarray,
    P_0_ends: np.ndarray,
    U_fut: np.ndarray,
    *,
    physics: Optional[BaselinePhysicsContext] = None,
    cadence_s: float = 3600.0,
) -> Dict[str, np.ndarray]:
    """Baseline 2 (`causal_steady_weymouth`): Causal inventory + brentq upstream steady solver.

    Strictly forbids reading future ground-truth pressures.
    """
    validate_model_input_keys({"X_hist": X_hist, "P_0_ends": P_0_ends, "U_fut": U_fut})

    x_h = np.asarray(X_hist, dtype=np.float64)
    p0 = np.asarray(P_0_ends, dtype=np.float64)
    u_f = np.asarray(U_fut, dtype=np.float64)
    n_win = p0.shape[0]
    L_F = u_f.shape[1]
    dt = float(cadence_s)

    ctx = physics if physics is not None else get_baseline_physics_context()

    P_ends_hat = np.empty((n_win, L_F, 2), dtype=np.float64)
    M_hat = np.empty((n_win, L_F), dtype=np.float64)

    for w in range(n_win):
        p_in0 = float(p0[w, 0])
        p_out0 = float(p0[w, 1])
        m_bar0 = 0.5 * (float(x_h[w, -1, 1]) + float(x_h[w, -1, 4]))
        T_in0 = float(x_h[w, -1, 2])
        T_out0 = float(x_h[w, -1, 5])

        m_curr = ctx.estimate_initial_steady_inventory(p_in0, p_out0, m_bar0, T_in0, T_out0)

        m_in_sched = u_f[w, :, 0]
        T_in_sched = u_f[w, :, 1]
        m_out_sched = u_f[w, :, 2]
        T_out_sched = u_f[w, :, 3]

        for tau in range(L_F):
            m_in_r = float(m_in_sched[tau])
            m_out_r = float(m_out_sched[tau])
            m_curr += dt * (m_in_r - m_out_r)
            M_hat[w, tau] = m_curr

            m_bar_tau = 0.5 * (m_in_r + m_out_r)
            p_in_hat, p_out_hat = ctx.solve_p_ends_for_inventory(
                m_curr,
                m_bar_tau,
                float(T_in_sched[tau]),
                float(T_out_sched[tau]),
                bounds_bar=_BRENTQ_BOUNDS_BAR,
            )
            P_ends_hat[w, tau, 0] = p_in_hat
            P_ends_hat[w, tau, 1] = p_out_hat

    return {
        "P_ends_hat": P_ends_hat,
        "linepack_hat_kg": M_hat,
    }


def predict_damped_linear_extrap(
    X_hist: np.ndarray,
    P_0_ends: np.ndarray,
    U_fut: np.ndarray,
    *,
    cadence_s: float = 3600.0,
    tau_damp_h: float = 6.0,
    slope_window_h: float = 3.0,
    clip_bounds_bar: Tuple[float, float] = (10.0, 100.0),
) -> Dict[str, np.ndarray]:
    """Baseline 3 (`damped_linear_extrap`): Exponentially damped (tau=6h) linear slope from final 3h."""
    validate_model_input_keys({"X_hist": X_hist, "P_0_ends": P_0_ends, "U_fut": U_fut})

    x_h = np.asarray(X_hist, dtype=np.float64)
    p0 = np.asarray(P_0_ends, dtype=np.float64)
    u_f = np.asarray(U_fut, dtype=np.float64)

    n_win, L_H, _ = x_h.shape
    L_F = u_f.shape[1]
    dt_h = float(cadence_s) / 3600.0

    # Extract observed boundary pressures [P_in, P_out] over the final slope_window_h hours.
    n_intervals = max(1, int(round(float(slope_window_h) / dt_h)))
    n_pts = min(L_H, n_intervals + 1)
    p_tail = x_h[:, L_H - n_pts :, [0, 3]]  # (W, n_pts, 2)

    if n_pts >= 2:
        t_rel = (np.arange(n_pts, dtype=np.float64) - (n_pts - 1)) * dt_h  # [-3, -2, -1, 0] h
        t_centered = t_rel - t_rel.mean()
        denom = float(np.sum(t_centered * t_centered))
        slope = np.sum(t_centered[None, :, None] * p_tail, axis=1) / denom  # (W, 2) [bar/h]
    else:
        slope = np.zeros((n_win, 2), dtype=np.float64)

    lead_h = np.arange(1, L_F + 1, dtype=np.float64) * dt_h  # (L_F,)
    damp_factor = float(tau_damp_h) * (1.0 - np.exp(-lead_h / float(tau_damp_h)))  # (L_F,)

    P_ends_hat = p0[:, None, :] + slope[:, None, :] * damp_factor[None, :, None]
    P_ends_hat = np.clip(P_ends_hat, float(clip_bounds_bar[0]), float(clip_bounds_bar[1]))

    return {
        "P_ends_hat": P_ends_hat,
    }


def _compute_error_metrics(
    P_ends_hat: np.ndarray,
    P_ends_true: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute RMSE, MAE, p95 overall and per-station [bar] over a subset of windows."""
    n_win = int(P_ends_hat.shape[0])
    if n_win == 0:
        return {
            "n_windows": 0,
            "rmse_bar": None,
            "mae_bar": None,
            "p95_bar": None,
            "p_in_rmse_bar": None,
            "p_out_rmse_bar": None,
            "predictions_all_finite": True,
        }

    pred_finite = bool(np.all(np.isfinite(P_ends_hat)))
    if P_ends_true is None or not np.all(np.isfinite(P_ends_true)):
        return {
            "n_windows": n_win,
            "rmse_bar": None,
            "mae_bar": None,
            "p95_bar": None,
            "p_in_rmse_bar": None,
            "p_out_rmse_bar": None,
            "predictions_all_finite": pred_finite,
        }

    err = np.asarray(P_ends_hat, dtype=np.float64) - np.asarray(P_ends_true, dtype=np.float64)
    abs_err = np.abs(err)
    return {
        "n_windows": n_win,
        "rmse_bar": float(np.sqrt(np.mean(err * err))),
        "mae_bar": float(np.mean(abs_err)),
        "p95_bar": float(np.percentile(abs_err, 95.0)),
        "p_in_rmse_bar": float(np.sqrt(np.mean(err[:, :, 0] ** 2))),
        "p_out_rmse_bar": float(np.sqrt(np.mean(err[:, :, 1] ** 2))),
        "predictions_all_finite": pred_finite,
    }


def _evaluate_single_dataset(
    inputs: Mapping[str, np.ndarray],
    *,
    targets: Optional[Mapping[str, np.ndarray]] = None,
    physics: Optional[BaselinePhysicsContext] = None,
    cadence_s: float = 3600.0,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Run all 3 strictly causal baselines on one split/batch and stratify metrics by window_class."""
    # Extract strictly allowlisted SCADA-observable model inputs ONLY.
    # Ground-truth future P_ends_fut is never passed into any baseline predictor.
    model_inputs = {
        "X_hist": np.asarray(inputs["X_hist"], dtype=np.float64),
        "P_0_ends": np.asarray(inputs["P_0_ends"], dtype=np.float64),
        "U_fut": np.asarray(inputs["U_fut"], dtype=np.float64),
    }
    validate_model_input_keys(model_inputs)

    n_win = int(model_inputs["P_0_ends"].shape[0])
    ctx = physics if physics is not None else get_baseline_physics_context()

    # Resolve ground-truth targets for scoring ONLY (never read by predictors).
    p_true: Optional[np.ndarray] = None
    if targets is not None and "P_ends_fut" in targets and targets["P_ends_fut"] is not None:
        p_true = np.asarray(targets["P_ends_fut"], dtype=np.float64)
    elif "P_ends_fut" in inputs and inputs["P_ends_fut"] is not None:
        cand = np.asarray(inputs["P_ends_fut"], dtype=np.float64)
        if np.all(np.isfinite(cand)):
            p_true = cand

    w_classes_raw = None
    if targets is not None and "window_class" in targets:
        w_classes_raw = targets["window_class"]
    elif "window_class" in inputs:
        w_classes_raw = inputs["window_class"]
    if w_classes_raw is None:
        w_classes = np.full(n_win, "unknown", dtype=object)
    else:
        w_classes = np.asarray([str(c) for c in w_classes_raw], dtype=object)

    pred_pers = predict_persistence(
        model_inputs["X_hist"],
        model_inputs["P_0_ends"],
        model_inputs["U_fut"],
        physics=ctx,
        cadence_s=cadence_s,
    )
    pred_weym = predict_causal_steady_weymouth(
        model_inputs["X_hist"],
        model_inputs["P_0_ends"],
        model_inputs["U_fut"],
        physics=ctx,
        cadence_s=cadence_s,
    )
    pred_damp = predict_damped_linear_extrap(
        model_inputs["X_hist"],
        model_inputs["P_0_ends"],
        model_inputs["U_fut"],
        cadence_s=cadence_s,
    )

    all_preds = {
        "persistence": pred_pers,
        "causal_steady_weymouth": pred_weym,
        "damped_linear_extrap": pred_damp,
    }

    baselines_report: Dict[str, Any] = {}
    for bname, pred_dict in all_preds.items():
        p_hat = pred_dict["P_ends_hat"]
        if not np.all(np.isfinite(p_hat)):
            raise RuntimeError(
                f"Causal baseline {bname!r} produced non-finite predictions! "
                "Verify inputs X_hist, P_0_ends, U_fut are finite."
            )
        strat: Dict[str, Any] = {
            "overall": _compute_error_metrics(p_hat, p_true),
        }
        for cls_name in WINDOW_CLASSES:
            mask = w_classes == cls_name
            p_hat_sub = p_hat[mask]
            p_true_sub = p_true[mask] if p_true is not None else None
            strat[cls_name] = _compute_error_metrics(p_hat_sub, p_true_sub)
        baselines_report[bname] = strat

    result: Dict[str, Any] = {
        "n_windows": n_win,
        "window_class_counts": {
            cls_name: int(np.sum(w_classes == cls_name)) for cls_name in WINDOW_CLASSES
        },
        "baselines": baselines_report,
    }
    if return_predictions:
        result["predictions"] = all_preds
    return result


def evaluate_baselines(
    source: Union[str, Path, Mapping[str, Any]],
    *,
    splits: Optional[Sequence[str]] = None,
    targets: Optional[Mapping[str, np.ndarray]] = None,
    max_windows_per_split: Optional[int] = None,
    sim_config_path: Optional[Union[str, Path]] = None,
    cadence_s: Optional[float] = None,
    return_predictions: bool = False,
) -> Dict[str, Any]:
    """Compute Gate C.4 causal baseline scorecard across val, test, and ood_* splits.

    Parameters
    ----------
    source : str | Path | Mapping[str, Any]
        Either a compiled Phase-2 projection directory containing ``shards/<split>/shard_*.parquet``
        (and optional ``prepare_card.json``), OR an in-memory window batch mapping containing
        ``X_hist``, ``P_0_ends``, ``U_fut`` (and optional ``P_ends_fut``, ``window_class``).
    splits : sequence of str, optional
        Splits to evaluate when ``source`` is a projection directory. Defaults to all non-train
        splits present (``val``, ``test``, and every ``ood_*`` directory).
    targets : Mapping[str, np.ndarray], optional
        Optional separate ground-truth dict (``P_ends_fut``, ``window_class``) for scoring
        when ``source`` is an in-memory batch whose ``P_ends_fut`` has been poisoned with NaN
        to verify zero future-pressure leakage (T-12).
    max_windows_per_split : int, optional
        Optional cap on evaluated windows per split.
    sim_config_path : str | Path, optional
        Path to ``configs/simulation_config.json`` (defaults to repo config).
    cadence_s : float, optional
        Cadence in seconds (auto-read from ``prepare_card.json`` if available, else 3600.0).
    return_predictions : bool, default False
        If True, include raw predicted arrays in each split's output dict.
    """
    t0 = time.perf_counter()
    ctx = get_baseline_physics_context(sim_config_path)

    # Case 1: In-memory batch mapping (used directly by T-12 and unit tests).
    if isinstance(source, Mapping):
        eff_dt = float(cadence_s) if cadence_s is not None else 3600.0
        single = _evaluate_single_dataset(
            source,
            targets=targets,
            physics=ctx,
            cadence_s=eff_dt,
            return_predictions=return_predictions,
        )
        return {
            "schema_version": "sml-baselines-v4.1",
            "cadence_s": eff_dt,
            "splits": {"eval": single},
            "baselines": single["baselines"],
            "wall_s": float(time.perf_counter() - t0),
            **({"predictions": single["predictions"]} if return_predictions else {}),
        }

    # Case 2: Compiled Phase-2 projection directory on disk.
    proj_dir = Path(source)
    shards_root = proj_dir / "shards"
    if not shards_root.exists():
        raise FileNotFoundError(f"Shards directory not found under {proj_dir}")

    eff_dt = float(cadence_s) if cadence_s is not None else 3600.0
    card_path = proj_dir / "prepare_card.json"
    if cadence_s is None and card_path.exists():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        eff_dt = float(card.get("config", {}).get("cadence_s", 3600.0))

    if splits is None:
        avail = sorted(p.name for p in shards_root.iterdir() if p.is_dir())
        eval_splits = [s for s in avail if s == "val" or s == "test" or s.startswith("ood_")]
        if not eval_splits:
            eval_splits = avail
    else:
        eval_splits = list(splits)

    req_cols = ["X_hist", "P_0_ends", "U_fut", "P_ends_fut", "window_class"]
    split_results: Dict[str, Any] = {}
    for sp in eval_splits:
        sp_dir = shards_root / sp
        shard_files = sorted(sp_dir.glob("shard_*.parquet"))
        if not shard_files:
            continue
        arrs = load_shard_arrays(
            shard_files,
            columns=req_cols,
            max_windows=max_windows_per_split,
        )
        # Structurally isolate inputs from ground-truth targets before calling predictors.
        obs_inputs = {
            "X_hist": arrs["X_hist"],
            "P_0_ends": arrs["P_0_ends"],
            "U_fut": arrs["U_fut"],
        }
        gt_targets = {
            "P_ends_fut": arrs["P_ends_fut"],
            "window_class": arrs["window_class"],
        }
        split_results[sp] = _evaluate_single_dataset(
            obs_inputs,
            targets=gt_targets,
            physics=ctx,
            cadence_s=eff_dt,
            return_predictions=return_predictions,
        )

    return {
        "schema_version": "sml-baselines-v4.1",
        "projection_dir": str(proj_dir),
        "cadence_s": eff_dt,
        "splits": split_results,
        "wall_s": float(time.perf_counter() - t0),
    }

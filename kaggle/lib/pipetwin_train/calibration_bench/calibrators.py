"""Online Calibration Methodology Arena (`M0`--`M7`) for PipeTwin-450 (SPEC-CAL-BENCH-V1.0 §4).

Implements the unified ``BaseOnlineCalibrator`` contract and eight zero-retraining
online parameter-estimation methodologies evaluated strictly in ``torch.float32``
against a frozen ``BasePipelineSurrogate``:

- ``M0`` (``lbfgs_baseline``): Exact reproduction of ``OnlineMHEEvaluator``
  (PyTorch L-BFGS, full 168 h rollout, rational excitation gate).
- ``M1`` (``lbfgs_unconstrained_48h``): Logit-reparameterized L-BFGS over
  truncated 48 h rollout with smooth sigmoid excitation gating.
- ``M2`` (``lm_batched_static``): Batched ``torch.no_grad()`` Levenberg-Marquardt
  (``bs=4`` forward FD or ``bs=7`` central FD) + 8-point Sobol cold start + static diagonal prior.
- ``M3`` (``lm_fisher_recursive``): Primary contender — Batched LM with recursive
  bounded-eigenvalue ``3x3`` Fisher Information arrival cost.
- ``M4`` (``lm_extended_window``): Batched Fisher LM with extended calibration
  windows ``W in {72h, 96h}``.
- ``M5`` (``lm_huber_robust``): IRLS Huber-weighted Robust Batched Fisher LM.
- ``M6`` (``ukf_sigma_point``): Single-pass ``bs=7`` sigma-point Unscented Kalman Filter.
- ``M7`` (``hybrid_physics_warm_lm``): Analytical Haaland/Weymouth + GERG-2008 EOS
  mass-balance warm start refined with Huber Robust Fisher LM (``M5``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np
import torch

from ..data_loader import (
    PCHIP_F_SHAPE_40,
    PIPELINE_DIAMETER_M,
    PIPELINE_GRAVITY_M_S2,
    PIPELINE_LENGTH_M,
    PIPELINE_ROUGHNESS_M,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    THETA_PRIOR_STD,
)
from ..mhe_eval import OnlineMHEEvaluator, excitation_map_weights
from ..models import unwrap_model
from ..physics import TorchPVTTable


# Canonical PipeTwin-450 trunkline elevation difference (Outlet 751 m - Inlet 462 m)
PIPELINE_DELTA_Z_M: float = 289.0
DEFAULT_GAS_VISCOSITY_PA_S: float = 1.2e-5
# Scaled to ~1e-3 in normalized theta space (THETA_PRIOR_STD = (0.289, 0.101, 1.299))
DEFAULT_FD_DELTAS: Tuple[float, float, float] = (3.0e-4, 1.0e-4, 1.3e-3)
DEFAULT_PRIOR_COV_DIAG: Tuple[float, float, float] = tuple(
    float(s) ** 2 for s in THETA_PRIOR_STD
)


@dataclass
class CalibrationStepResult:
    """Standardized output contract returned by ``BaseOnlineCalibrator.update``."""

    theta_hat: np.ndarray  # (3,) float64 [alpha_eps, k_c, eps_drift_kg_s]
    theta_cov: np.ndarray  # (3, 3) float64 posterior covariance
    cost_init: float
    cost_final: float
    n_iter: int
    n_feval: int
    wall_ms: float
    converged: bool
    n_forward_passes: int = 0
    hit_max_iter: bool = False
    clipped_at_bounds: bool = False
    innovations_cm: Optional[np.ndarray] = None  # (W,) float32 obs - pred
    innovations_diff: Optional[np.ndarray] = None  # (W,) float32 obs - pred
    jacobian_final: Optional[np.ndarray] = None  # (2W, 3) float64 weighted residual Jacobian
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared float32 Truncated Forward & Calibrated Rollout Primitives
# ---------------------------------------------------------------------------


def _ensure_batched_f32(t: torch.Tensor, target_ndim: int, device: torch.device) -> torch.Tensor:
    out = t.detach().to(device=device, dtype=torch.float32)
    if out.ndim == target_ndim - 1:
        out = out.unsqueeze(0)
    if out.ndim != target_ndim:
        raise ValueError(
            f"Expected {target_ndim}D (or {target_ndim - 1}D) tensor, got shape {tuple(t.shape)}"
        )
    return out


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_cm_and_diff(
    p_ends: torch.Tensor,
    p0_ends: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute common-mode ``P_bar`` (optionally anchored at ``P0_bar``) and ``dP = P_in - P_out``."""
    p_bar = 0.5 * (p_ends[..., 0] + p_ends[..., 1])
    if p0_ends is not None:
        p0_bar = 0.5 * (p0_ends[..., 0:1] + p0_ends[..., 1:2])
        p_cm = p_bar - p0_bar
    else:
        p_cm = p_bar
    p_diff = p_ends[..., 0] - p_ends[..., 1]
    return p_cm, p_diff


def forward_p_ends_truncated(
    model: Any,
    x_hist_norm: torch.Tensor,
    p0_ends: torch.Tensor,
    u_fut_norm: torch.Tensor,
    theta_norm: torch.Tensor,
    *,
    window_steps: Optional[int] = None,
    encoded_hist: Any = None,
) -> torch.Tensor:
    """Run strictly ``float32`` surrogate forward pass truncated to ``window_steps`` decoder steps.

    Guarantees exact prefix parity (``< 1e-6`` max absolute difference in ``float32``)
    with the first ``W`` steps of the full 168-step rollout for causal architectures
    (``pi_gru``, ``pi_lstm``, ``transformer``).
    """
    raw_model = unwrap_model(model)
    dev_type = p0_ends.device.type
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        xh = x_hist_norm.float()
        p0 = p0_ends.float()
        uf = u_fut_norm.float()
        th = theta_norm.float()
        if hasattr(raw_model, "forward_p_ends"):
            return raw_model.forward_p_ends(
                xh,
                p0,
                uf,
                th,
                window_steps=window_steps,
                encoded_hist=encoded_hist,
            ).float()
        seq_in = int(uf.shape[1])
        w_eff = seq_in if window_steps is None else max(1, min(int(window_steps), seq_in))
        is_causal = getattr(raw_model, "arch_name", "") in ("pi_gru", "pi_lstm", "transformer")
        u_use = uf[:, :w_eff, :] if (is_causal and w_eff < seq_in) else uf
        preds = raw_model(xh, p0, u_use, th)
        return preds["P_ends_fut"][:, :w_eff, :].float()


@torch.no_grad()
def predict_calibrated_horizon(
    model: Any,
    normalizer: Any,
    device: torch.device,
    X_hist: torch.Tensor,
    P_0_ends: torch.Tensor,
    U_fut: torch.Tensor,
    theta_hat: Sequence[float],
) -> Dict[str, np.ndarray]:
    """Identical strict ``float32`` 168 h calibrated rollout shared by all ``M0``--``M7`` methods."""
    raw_model = unwrap_model(model)
    raw_model.eval()
    xh_b = _ensure_batched_f32(X_hist, 3, device)
    p0_b = _ensure_batched_f32(P_0_ends, 2, device)
    uf_b = _ensure_batched_f32(U_fut, 3, device)
    th_t = (
        torch.tensor([float(v) for v in theta_hat], dtype=torch.float32, device=device)
        .unsqueeze(0)
        .expand(xh_b.shape[0], -1)
    )
    with torch.amp.autocast(device_type=device.type, enabled=False):
        preds = raw_model(
            normalizer.norm_x_hist(xh_b).float(),
            p0_b,
            normalizer.norm_u_fut(uf_b).float(),
            normalizer.norm_theta(th_t).float(),
        )
    p_ends = preds["P_ends_fut"][0].detach().float().cpu().numpy().astype(np.float32)
    lp_raw = preds["linepack_kg"][0].detach().float().cpu().numpy().astype(np.float32)
    lp = lp_raw[:, 0] if (lp_raw.ndim == 2 and lp_raw.shape[-1] == 1) else lp_raw.ravel()
    return {"P_ends_pred": p_ends, "linepack_pred_kg": lp}


# ---------------------------------------------------------------------------
# Regularization, Eigen-Clipping, Sobol Screening & Physics Warm Start
# ---------------------------------------------------------------------------


def smooth_sigmoid_map_weights(
    a_tau: float,
    *,
    base_lambdas: Tuple[float, float, float] = (1.0, 2.0, 0.5),
    kc_steady_lambda: float = 120.0,
    a_ref: float = 2.5e-9,
    log_slope: float = 2.5,
) -> Tuple[float, float, float]:
    """Smooth log-sigmoid excitation gate on ``a_tau`` for ``k_c`` MAP regularization."""
    a_pos = max(float(a_tau), 1.0e-16)
    ref = max(float(a_ref), 1.0e-16)
    z = float(log_slope) * math.log10(a_pos / ref)
    z = max(-40.0, min(40.0, z))
    # steady_gate -> 1.0 when a_tau << a_ref; -> 0.0 when a_tau >> a_ref
    steady_gate = 1.0 / (1.0 + math.exp(z))
    lam_alpha = float(base_lambdas[0])
    lam_kc = float(base_lambdas[1]) + (float(kc_steady_lambda) - float(base_lambdas[1])) * steady_gate
    lam_drift = float(base_lambdas[2])
    return (lam_alpha, lam_kc, lam_drift)


def clip_symmetric_eigenvalues(
    mat: np.ndarray,
    eig_min: float = 0.25,
    eig_max: float = 1.0e4,
) -> np.ndarray:
    """Project a symmetric matrix onto SPD cone with eigenvalues in ``[eig_min, eig_max]``."""
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.clip(eigvals, float(eig_min), float(eig_max))
    out = (eigvecs * clipped[None, :]) @ eigvecs.T
    return 0.5 * (out + out.T)


def _sobol_cold_start_grid(
    n_points: int,
    theta_lo: np.ndarray,
    theta_hi: np.ndarray,
    anchor: np.ndarray,
    seed: int = 20261205,
) -> np.ndarray:
    """Build deterministic ``(n_points, 3)`` Sobol screening grid including ``anchor`` at row 0."""
    n_pts = max(1, int(n_points))
    lo = np.asarray(theta_lo, dtype=np.float64)
    hi = np.asarray(theta_hi, dtype=np.float64)
    anc = np.clip(np.asarray(anchor, dtype=np.float64), lo, hi)
    if n_pts == 1:
        return anc.reshape(1, 3)

    # Low-discrepancy Sobol points via torch.quasirandom.SobolEngine (pure PyTorch, zero scipy dependency)
    n_sobol = n_pts - 1
    try:
        eng = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=int(seed))
        u = eng.draw(n_sobol).numpy().astype(np.float64)
    except Exception:
        rng = np.random.default_rng(int(seed))
        u = rng.uniform(0.0, 1.0, size=(n_sobol, 3))

    # Keep interior margin of 5% so finite-difference steps start away from hard box walls
    margin = 0.05 * (hi - lo)
    pts = (lo + margin) + u * ((hi - margin) - (lo + margin))
    return np.vstack([anc.reshape(1, 3), pts])


def _haaland_friction_scalar(re_val: float, eps_d: float) -> float:
    """Explicit Haaland Darcy friction factor matching ``engine/friction.py``."""
    eps_safe = eps_d if (math.isfinite(eps_d) and eps_d > 0.0) else 1.0e-7
    term1 = (eps_safe / 3.7) ** 1.11
    r = abs(float(re_val))
    if not math.isfinite(r):
        inv_sqrt = -1.8 * math.log10(term1 + 1.0e-30)
        return (1.0 / inv_sqrt) ** 2
    if r < 1.0e-3:
        return 0.0
    if r < 2300.0:
        return 64.0 / r
    term2 = 6.9 / r
    inv_sqrt = -1.8 * math.log10(term1 + term2 + 1.0e-30)
    return (1.0 / inv_sqrt) ** 2


@torch.no_grad()
def estimate_physics_warm_start(
    X_hist: torch.Tensor,
    P_0_ends: torch.Tensor,
    U_win: torch.Tensor,
    P_obs_win: torch.Tensor,
    pvt_table: Optional[TorchPVTTable] = None,
    *,
    theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
    theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
    dt_s: float = 3600.0,
) -> np.ndarray:
    """Analytical Weymouth/Haaland roughness + GERG-2008 EOS mass-balance warm start for ``M7``.

    1. Estimates ``eps_drift_0`` from cumulative meter-frame mass imbalance minus
       GERG-2008 EOS inventory change across the observation window ``W``.
    2. Estimates ``alpha_eps_0`` by inverting the steady Haaland Darcy-Weisbach
       pressure drop equation after subtracting hydrostatic elevation drop (289 m).
    """
    prior = np.asarray(theta_prior, dtype=np.float64).copy()
    lo = np.asarray([b[0] for b in theta_bounds], dtype=np.float64)
    hi = np.asarray([b[1] for b in theta_bounds], dtype=np.float64)

    xh = X_hist.detach().cpu().float()
    if xh.ndim == 3:
        xh = xh[0]
    p0 = P_0_ends.detach().cpu().float()
    if p0.ndim == 2:
        p0 = p0[0]
    uw = U_win.detach().cpu().float()
    if uw.ndim == 3:
        uw = uw[0]
    po = P_obs_win.detach().cpu().float()
    if po.ndim == 3:
        po = po[0]

    w_len = min(int(uw.shape[0]), int(po.shape[0]))
    if w_len < 1:
        return np.clip(prior, lo, hi)

    uw_h = uw[:w_len].numpy().astype(np.float64)
    po_h = po[:w_len].numpy().astype(np.float64)
    p0_np = p0.numpy().astype(np.float64)
    xh_np = xh.numpy().astype(np.float64)

    m_in_obs = uw_h[:, 0]
    t_in_k = uw_h[:, 1]
    m_out = uw_h[:, 2]
    t_out_k = uw_h[:, 3]

    # --- 1. EOS mass-balance drift estimate ---
    eps_drift_hat = float(prior[2])
    dm_dt_eos = 0.0
    rho_mean = 42.0  # physical fallback [kg/m^3] around ~58 bar, ~300 K
    if pvt_table is not None:
        try:
            pvt_dev = pvt_table.rho_grid.device
            s_nodes = torch.linspace(0.0, 1.0, pvt_table.n_nodes, dtype=torch.float32, device=pvt_dev)

            # Start state at t=0: P_0_ends and final lookback temperatures (or first U_win temp)
            t_in_0 = float(xh_np[-1, 2]) if xh_np.shape[0] > 0 else float(t_in_k[0])
            t_out_0 = float(xh_np[-1, 5]) if xh_np.shape[0] > 0 else float(t_out_k[0])
            p_nodes_0 = (1.0 - s_nodes) * float(p0_np[0]) + s_nodes * float(p0_np[1])
            p_nodes_end = (1.0 - s_nodes) * float(po_h[-1, 0]) + s_nodes * float(po_h[-1, 1])

            p_pair = torch.stack([p_nodes_0, p_nodes_end], dim=0)  # (2, 40)
            tin_pair = torch.tensor([t_in_0, float(t_in_k[-1])], dtype=torch.float32, device=pvt_dev)
            tout_pair = torch.tensor([t_out_0, float(t_out_k[-1])], dtype=torch.float32, device=pvt_dev)
            m_pair = pvt_table.compute_linepack_eos(
                p_pair, tin_pair, tout_pair, float(prior[1])
            )
            m_start = float(m_pair[0].item())
            m_end = float(m_pair[1].item())
            dm_dt_eos = (m_end - m_start) / max(float(w_len) * float(dt_s), 1.0)

            # Mean gas density over the window for Weymouth/Haaland calculation
            p_bar_pa = torch.tensor(
                [0.5 * float(np.mean(po_h[:, 0] + po_h[:, 1])) * 1.0e5],
                dtype=torch.float32,
                device=pvt_dev,
            )
            f_mean = float(np.mean(PCHIP_F_SHAPE_40))
            t_bar_k = torch.tensor(
                [float(np.mean(t_in_k + f_mean * (t_out_k - t_in_k)))],
                dtype=torch.float32,
                device=pvt_dev,
            )
            rho_t, _ = pvt_table.lookup(p_bar_pa, t_bar_k)
            rho_val = float(rho_t[0].item())
            if math.isfinite(rho_val) and rho_val > 5.0:
                rho_mean = rho_val
        except Exception:
            dm_dt_eos = 0.0

    raw_drift = float(np.mean(m_in_obs - m_out)) - dm_dt_eos
    if math.isfinite(raw_drift):
        eps_drift_hat = float(np.clip(raw_drift, lo[2], hi[2]))

    # --- 2. Steady Haaland/Weymouth roughness ratio inversion ---
    alpha_hat = float(prior[0])
    m_in_corr = m_in_obs - eps_drift_hat
    m_bar_series = 0.5 * (m_in_corr + m_out)
    m_bar_mean = float(np.mean(m_bar_series))
    dp_obs_bar = float(np.mean(po_h[:, 0] - po_h[:, 1]))
    dp_grav_bar = (rho_mean * PIPELINE_GRAVITY_M_S2 * PIPELINE_DELTA_Z_M) / 1.0e5
    dp_fric_obs_bar = dp_obs_bar - dp_grav_bar

    if abs(m_bar_mean) > 15.0 and dp_fric_obs_bar > 0.25 and math.isfinite(dp_fric_obs_bar):
        area = math.pi * (PIPELINE_DIAMETER_M ** 2) / 4.0
        re_val = abs(m_bar_mean) * PIPELINE_DIAMETER_M / (area * DEFAULT_GAS_VISCOSITY_PA_S)
        # Dynamic head factor: dP_fric [bar] = f * coeff
        # Using mean of m*|m| across window captures flow variations slightly better than mean(m)^2
        m_sq_mean = float(np.mean(m_bar_series * np.abs(m_bar_series)))
        if m_sq_mean > 100.0:
            coeff_bar = (
                (PIPELINE_LENGTH_M / (2.0 * PIPELINE_DIAMETER_M))
                * (m_sq_mean / (rho_mean * (area ** 2)))
                / 1.0e5
            )
            eps0_d = PIPELINE_ROUGHNESS_M / PIPELINE_DIAMETER_M
            # Monotone 1-D inversion over [lo[0], hi[0]] via 24-step bisection
            a_lo, a_hi = float(lo[0]), float(hi[0])
            dp_lo = _haaland_friction_scalar(re_val, a_lo * eps0_d) * coeff_bar
            dp_hi = _haaland_friction_scalar(re_val, a_hi * eps0_d) * coeff_bar
            if dp_fric_obs_bar <= dp_lo:
                alpha_hat = a_lo
            elif dp_fric_obs_bar >= dp_hi:
                alpha_hat = a_hi
            else:
                for _ in range(24):
                    a_mid = 0.5 * (a_lo + a_hi)
                    dp_mid = _haaland_friction_scalar(re_val, a_mid * eps0_d) * coeff_bar
                    if dp_mid < dp_fric_obs_bar:
                        a_lo = a_mid
                    else:
                        a_hi = a_mid
                alpha_hat = 0.5 * (a_lo + a_hi)

    theta_warm = np.array([alpha_hat, float(prior[1]), eps_drift_hat], dtype=np.float64)
    return np.clip(theta_warm, lo, hi)


# ---------------------------------------------------------------------------
# Unified Calibrator Abstract Base Class (SPEC-CAL-BENCH-V1.0 §4.1)
# ---------------------------------------------------------------------------


class BaseOnlineCalibrator(ABC):
    """Unified strict ``float32`` interface shared by all ``M0``--``M7`` methodologies."""

    method_id: str = "M?"
    name: str = "base"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        cov_prior: Optional[np.ndarray] = None,
        pvt_table: Optional[TorchPVTTable] = None,
    ) -> None:
        self.model = unwrap_model(model).to(device=device, dtype=torch.float32)
        self.model.eval()
        for p in self.model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)
        self.normalizer = normalizer
        self.device = device
        self.window_hours = int(window_hours)
        self.pvt_table = pvt_table

        self.theta_lo_np = np.asarray([float(b[0]) for b in theta_bounds], dtype=np.float64)
        self.theta_hi_np = np.asarray([float(b[1]) for b in theta_bounds], dtype=np.float64)
        self.theta_span_np = self.theta_hi_np - self.theta_lo_np
        self.theta_lo_t = torch.tensor(self.theta_lo_np, dtype=torch.float32, device=device)
        self.theta_hi_t = torch.tensor(self.theta_hi_np, dtype=torch.float32, device=device)
        self.theta_span_t = self.theta_hi_t - self.theta_lo_t

        self.nominal_prior = np.asarray(theta_prior, dtype=np.float64).copy()
        self.nominal_cov = (
            np.asarray(cov_prior, dtype=np.float64).copy()
            if cov_prior is not None
            else np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))
        )
        self.theta_curr = self.nominal_prior.copy()
        self.cov_curr = self.nominal_cov.copy()
        self.reset(self.nominal_prior, self.nominal_cov)

    def reset(self, theta_prior: np.ndarray, cov_prior: np.ndarray) -> None:
        """Reset online estimator state at the start of a new scenario trajectory."""
        self.nominal_prior = np.clip(
            np.asarray(theta_prior, dtype=np.float64).reshape(3).copy(),
            self.theta_lo_np,
            self.theta_hi_np,
        )
        cov_in = np.asarray(cov_prior, dtype=np.float64)
        if cov_in.ndim == 1:
            cov_in = np.diag(cov_in.reshape(3))
        self.nominal_cov = 0.5 * (cov_in.reshape(3, 3) + cov_in.reshape(3, 3).T)
        self.theta_curr = self.nominal_prior.copy()
        self.cov_curr = self.nominal_cov.copy()

    def _is_at_bounds(self, theta: np.ndarray, tol_frac: float = 1.0e-3) -> bool:
        margin = float(tol_frac) * self.theta_span_np
        return bool(
            np.any(theta <= self.theta_lo_np + margin)
            or np.any(theta >= self.theta_hi_np - margin)
        )

    @abstractmethod
    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        """Execute one causal rolling-origin parameter estimation update."""


# ---------------------------------------------------------------------------
# M0: Exact L-BFGS Baseline Reproduction (OnlineMHEEvaluator)
# ---------------------------------------------------------------------------


class LBFGSBaselineCalibrator(BaseOnlineCalibrator):
    """``M0`` (``lbfgs_baseline``): Exact reproduction of ``OnlineMHEEvaluator`` (168 h unroll)."""

    method_id: str = "M0"
    name: str = "lbfgs_baseline"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        max_iter: int = 20,
        w_cm: float = 1.0,
        w_diff: float = 1.0,
        base_lambdas: Tuple[float, float, float] = (1.0e-2, 5.0e-2, 1.0e-2),
        kc_steady_lambda: float = 5.0,
        a_ref: float = 2.5e-9,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        cov_prior: Optional[np.ndarray] = None,
        pvt_table: Optional[TorchPVTTable] = None,
    ) -> None:
        self.max_iter = int(max_iter)
        self.w_cm = float(w_cm)
        self.w_diff = float(w_diff)
        self.base_lambdas = tuple(float(x) for x in base_lambdas)
        self.kc_steady_lambda = float(kc_steady_lambda)
        self.a_ref = float(a_ref)
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            theta_bounds=theta_bounds,
            theta_prior=theta_prior,
            cov_prior=cov_prior,
            pvt_table=pvt_table,
        )
        self._evaluator = OnlineMHEEvaluator(
            model=self.model,
            normalizer=self.normalizer,
            device=self.device,
            w_cm=self.w_cm,
            w_diff=self.w_diff,
            base_lambdas=self.base_lambdas,
            kc_steady_lambda=self.kc_steady_lambda,
            a_ref=self.a_ref,
            theta_bounds=theta_bounds,
            theta_prior=theta_prior,
            window_hours=self.window_hours,
            max_iter=self.max_iter,
        )

    @torch.no_grad()
    def evaluate_objective(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        theta_eval: Sequence[float],
        *,
        theta_prior: Optional[Sequence[float]] = None,
    ) -> float:
        """Evaluate exact ``M0`` objective ``J(theta)`` (used directly by Phase A ``D-1``)."""
        xh_b = _ensure_batched_f32(X_hist, 3, self.device)
        p0_b = _ensure_batched_f32(P_0_ends, 2, self.device)
        uf_b = _ensure_batched_f32(U_win, 3, self.device)
        po_b = _ensure_batched_f32(P_obs_win, 3, self.device)
        h_eff = min(self.window_hours, int(po_b.shape[1]), int(uf_b.shape[1]))

        prior_vec = (
            np.asarray(theta_prior, dtype=np.float64)
            if theta_prior is not None
            else self.nominal_prior
        )
        prior_t = torch.tensor(prior_vec, dtype=torch.float32, device=self.device)
        th_t = torch.tensor([float(v) for v in theta_eval], dtype=torch.float32, device=self.device)
        lambdas = excitation_map_weights(
            float(a_tau),
            base_lambdas=self.base_lambdas,
            kc_steady_lambda=self.kc_steady_lambda,
            a_ref=self.a_ref,
        )
        lam_t = torch.tensor(lambdas, dtype=torch.float32, device=self.device)

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            preds = self.model(
                self.normalizer.norm_x_hist(xh_b).float(),
                p0_b,
                self.normalizer.norm_u_fut(uf_b).float(),
                self.normalizer.norm_theta(th_t.unsqueeze(0)).float(),
            )
            p_pred_h = preds["P_ends_fut"][:, :h_eff, :].float()
            d_cm_p, d_df_p = compute_cm_and_diff(p_pred_h, p0_b)
            d_cm_o, d_df_o = compute_cm_and_diff(po_b[:, :h_eff, :], p0_b)
            data_loss = torch.mean(
                torch.sum(
                    self.w_cm * ((d_cm_p - d_cm_o) ** 2)
                    + self.w_diff * ((d_df_p - d_df_o) ** 2),
                    dim=1,
                )
            )
            prior_loss = torch.sum(lam_t * ((th_t - prior_t) ** 2))
            return float((data_loss + prior_loss).item())

    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        h_eff = min(self.window_hours, int(P_obs_win.shape[-2]), int(U_win.shape[-2]))
        init_vec = self.nominal_prior if is_cold_start else self.theta_curr
        est = self._evaluator.estimate(
            X_hist=X_hist,
            P_0_ends=P_0_ends,
            U_fut=U_win,
            P_obs=P_obs_win,
            a_tau=float(a_tau),
            theta_init=init_vec,
            theta_prior=self.nominal_prior,
            max_iter=self.max_iter,
            window_hours=h_eff,
        )
        theta_hat = np.asarray(est["theta_hat"], dtype=np.float64).reshape(3)
        self.theta_curr = theta_hat.copy()
        n_iter = int(est["n_iters"])
        n_feval = int(est["n_func_evals"])
        hit_max = n_iter >= self.max_iter
        clipped = self._is_at_bounds(theta_hat)
        converged = (not hit_max) and np.all(np.isfinite(theta_hat))

        return CalibrationStepResult(
            theta_hat=theta_hat,
            theta_cov=self.cov_curr.copy(),
            cost_init=float(est["loss_init"]),
            cost_final=float(est["loss_final"]),
            n_iter=n_iter,
            n_feval=n_feval,
            n_forward_passes=n_feval + 1,
            wall_ms=float(est["latency_ms"]),
            converged=bool(converged),
            hit_max_iter=bool(hit_max),
            clipped_at_bounds=bool(clipped),
            innovations_cm=np.asarray(est["innovations_cm"], dtype=np.float32),
            innovations_diff=np.asarray(est["innovations_diff"], dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# M1: Logit-Reparameterized L-BFGS over Truncated 48 h Rollout
# ---------------------------------------------------------------------------


class LBFGSUnconstrained48hCalibrator(BaseOnlineCalibrator):
    """``M1`` (``lbfgs_unconstrained_48h``): Logit-reparameterized L-BFGS + 48 h truncated rollout."""

    method_id: str = "M1"
    name: str = "lbfgs_unconstrained_48h"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        max_iter: int = 20,
        sigma_cm: float = 0.15,
        sigma_diff: float = 0.15,
        base_lambdas: Tuple[float, float, float] = (1.0, 2.0, 0.5),
        kc_steady_lambda: float = 120.0,
        a_ref: float = 2.5e-9,
        log_slope: float = 2.5,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        cov_prior: Optional[np.ndarray] = None,
        pvt_table: Optional[TorchPVTTable] = None,
    ) -> None:
        self.max_iter = int(max_iter)
        self.sigma_cm = max(float(sigma_cm), 1.0e-3)
        self.sigma_diff = max(float(sigma_diff), 1.0e-3)
        self.base_lambdas = tuple(float(x) for x in base_lambdas)
        self.kc_steady_lambda = float(kc_steady_lambda)
        self.a_ref = float(a_ref)
        self.log_slope = float(log_slope)
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            theta_bounds=theta_bounds,
            theta_prior=theta_prior,
            cov_prior=cov_prior,
            pvt_table=pvt_table,
        )

    def _theta_to_z(self, theta_phys: torch.Tensor) -> torch.Tensor:
        eps = 1.0e-3
        frac = ((theta_phys - self.theta_lo_t) / self.theta_span_t).clamp(eps, 1.0 - eps)
        return torch.log(frac / (1.0 - frac))

    def _z_to_theta(self, z: torch.Tensor) -> torch.Tensor:
        return self.theta_lo_t + self.theta_span_t * torch.sigmoid(z)

    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        xh_b = _ensure_batched_f32(X_hist, 3, self.device)
        p0_b = _ensure_batched_f32(P_0_ends, 2, self.device)
        uf_b = _ensure_batched_f32(U_win, 3, self.device)
        po_b = _ensure_batched_f32(P_obs_win, 3, self.device)
        h_eff = min(self.window_hours, int(po_b.shape[1]), int(uf_b.shape[1]))

        p_obs_h = po_b[:, :h_eff, :]
        d_cm_obs, d_diff_obs = compute_cm_and_diff(p_obs_h, p0_b)

        prior_t = torch.tensor(self.nominal_prior, dtype=torch.float32, device=self.device)
        init_np = self.nominal_prior if is_cold_start else self.theta_curr
        init_t = torch.tensor(init_np, dtype=torch.float32, device=self.device)

        lambdas = smooth_sigmoid_map_weights(
            float(a_tau),
            base_lambdas=self.base_lambdas,
            kc_steady_lambda=self.kc_steady_lambda,
            a_ref=self.a_ref,
            log_slope=self.log_slope,
        )
        lam_t = torch.tensor(lambdas, dtype=torch.float32, device=self.device)

        x_hist_norm = self.normalizer.norm_x_hist(xh_b).float()
        u_fut_norm = self.normalizer.norm_u_fut(uf_b).float()

        z = self._theta_to_z(init_t).detach().clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [z],
            lr=1.0,
            max_iter=self.max_iter,
            history_size=10,
            tolerance_grad=1.0e-5,
            tolerance_change=1.0e-7,
            line_search_fn="strong_wolfe",
        )

        loss_init: Optional[float] = None
        loss_final: float = float("inf")
        n_feval = 0

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        # Pre-encode lookback history once ONLY when X_hist encoding is theta-independent
        encoded_hist = None
        if hasattr(self.model, "encode_history") and getattr(
            self.model, "can_cache_history_across_theta", True
        ):
            with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, enabled=False):
                encoded_hist = self.model.encode_history(x_hist_norm)

        with (
            torch.backends.cudnn.flags(enabled=False),
            torch.amp.autocast(device_type=self.device.type, enabled=False),
        ):

            def closure() -> torch.Tensor:
                nonlocal loss_init, loss_final, n_feval
                optimizer.zero_grad(set_to_none=True)
                theta_phys = self._z_to_theta(z)
                theta_norm = self.normalizer.norm_theta(theta_phys.unsqueeze(0)).float()
                p_pred_h = forward_p_ends_truncated(
                    self.model,
                    x_hist_norm,
                    p0_b,
                    u_fut_norm,
                    theta_norm,
                    window_steps=h_eff,
                    encoded_hist=encoded_hist,
                )
                d_cm_p, d_df_p = compute_cm_and_diff(p_pred_h, p0_b)
                r_cm = (d_cm_p - d_cm_obs) / self.sigma_cm
                r_df = (d_df_p - d_diff_obs) / self.sigma_diff
                data_loss = 0.5 * torch.sum(r_cm * r_cm + r_df * r_df)
                prior_loss = 0.5 * torch.sum(lam_t * ((theta_phys - prior_t) ** 2))
                total = data_loss + prior_loss
                total.backward()
                val_f = float(total.detach().item())
                if loss_init is None:
                    loss_init = val_f
                loss_final = val_f
                n_feval += 1
                return total

            optimizer.step(closure)

            with torch.no_grad():
                theta_hat_t = self._z_to_theta(z)
                theta_norm = self.normalizer.norm_theta(theta_hat_t.unsqueeze(0)).float()
                p_pred_h = forward_p_ends_truncated(
                    self.model,
                    x_hist_norm,
                    p0_b,
                    u_fut_norm,
                    theta_norm,
                    window_steps=h_eff,
                    encoded_hist=encoded_hist,
                )
                d_cm_p, d_df_p = compute_cm_and_diff(p_pred_h, p0_b)
                innov_cm = (d_cm_obs - d_cm_p)[0].cpu().numpy().astype(np.float32)
                innov_df = (d_diff_obs - d_df_p)[0].cpu().numpy().astype(np.float32)

        _sync_if_cuda(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        theta_hat = theta_hat_t.detach().cpu().numpy().astype(np.float64).reshape(3)
        self.theta_curr = theta_hat.copy()
        opt_state = optimizer.state.get(z, {})
        n_iter = int(opt_state.get("n_iter", min(self.max_iter, n_feval)))
        hit_max = n_iter >= self.max_iter
        clipped = self._is_at_bounds(theta_hat)

        return CalibrationStepResult(
            theta_hat=theta_hat,
            theta_cov=self.cov_curr.copy(),
            cost_init=float(loss_init if loss_init is not None else loss_final),
            cost_final=float(loss_final),
            n_iter=n_iter,
            n_feval=n_feval,
            n_forward_passes=n_feval + 1,
            wall_ms=float(wall_ms),
            converged=bool((not hit_max) and np.all(np.isfinite(theta_hat))),
            hit_max_iter=bool(hit_max),
            clipped_at_bounds=bool(clipped),
            innovations_cm=innov_cm,
            innovations_diff=innov_df,
        )


# ---------------------------------------------------------------------------
# M2: Batched Levenberg-Marquardt (Gauss-Newton, Static Prior + Sobol Cold Start)
# ---------------------------------------------------------------------------


class BatchedLMStaticCalibrator(BaseOnlineCalibrator):
    """``M2`` (``lm_batched_static``): Batched ``torch.no_grad()`` Levenberg-Marquardt core.

    At each iteration ``k`` packs ``bs=4`` (forward FD) or ``bs=7`` (central FD)
    candidates into a single fused cuDNN forward pass truncated to ``W`` steps,
    solves the exact ``3x3`` damped Gauss-Newton normal equations, and projects
    onto physical parameter box bounds.
    """

    method_id: str = "M2"
    name: str = "lm_batched_static"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        max_iter: int = 10,
        step_tol: float = 1.0e-4,
        sigma_cm: float = 0.15,
        sigma_diff: float = 0.15,
        fd_deltas: Tuple[float, float, float] = DEFAULT_FD_DELTAS,
        central_fd: bool = False,
        n_cold_sobol: int = 8,
        lm_lambda_init: float = 1.0e-2,
        lm_lambda_min: float = 1.0e-6,
        lm_lambda_max: float = 1.0e6,
        base_lambdas: Tuple[float, float, float] = (1.0, 2.0, 0.5),
        kc_steady_lambda: float = 120.0,
        a_ref: float = 2.5e-9,
        log_slope: float = 2.5,
        huber_delta_cm: Optional[float] = None,
        huber_delta_diff: Optional[float] = None,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        cov_prior: Optional[np.ndarray] = None,
        pvt_table: Optional[TorchPVTTable] = None,
    ) -> None:
        self.max_iter = int(max_iter)
        self.step_tol = float(step_tol)
        self.sigma_cm = max(float(sigma_cm), 1.0e-3)
        self.sigma_diff = max(float(sigma_diff), 1.0e-3)
        self.fd_deltas = np.asarray(fd_deltas, dtype=np.float64).reshape(3)
        self.central_fd = bool(central_fd)
        self.n_cold_sobol = max(1, int(n_cold_sobol))
        self.lm_lambda_init = float(lm_lambda_init)
        self.lm_lambda_min = float(lm_lambda_min)
        self.lm_lambda_max = float(lm_lambda_max)
        self.base_lambdas = tuple(float(x) for x in base_lambdas)
        self.kc_steady_lambda = float(kc_steady_lambda)
        self.a_ref = float(a_ref)
        self.log_slope = float(log_slope)
        self.huber_delta_cm = None if huber_delta_cm is None else float(huber_delta_cm)
        self.huber_delta_diff = None if huber_delta_diff is None else float(huber_delta_diff)
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            theta_bounds=theta_bounds,
            theta_prior=theta_prior,
            cov_prior=cov_prior,
            pvt_table=pvt_table,
        )

    def _get_arrival_cost_params(self, a_tau: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(theta_anchor (3,), W_p (3, 3))`` for the current update."""
        lam_a, lam_k, lam_d = smooth_sigmoid_map_weights(
            float(a_tau),
            base_lambdas=self.base_lambdas,
            kc_steady_lambda=self.kc_steady_lambda,
            a_ref=self.a_ref,
            log_slope=self.log_slope,
        )
        return self.nominal_prior.copy(), np.diag([lam_a, lam_k, lam_d])

    def _post_converge_hook(
        self,
        theta_hat: np.ndarray,
        J_final: np.ndarray,
        omega_final: np.ndarray,
        W_p_used: np.ndarray,
    ) -> np.ndarray:
        """Update internal state after LM convergence and return ``(3, 3)`` posterior covariance."""
        info_post = J_final.T @ (omega_final[:, None] * J_final) + W_p_used
        info_spd = clip_symmetric_eigenvalues(info_post, 1.0e-3, 1.0e8)
        cov_post = np.linalg.inv(info_spd)
        self.theta_curr = theta_hat.copy()
        self.cov_curr = 0.5 * (cov_post + cov_post.T)
        return self.cov_curr.copy()

    def _residual_and_weights(
        self,
        p_pred_np: np.ndarray,
        p_obs_np: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute weighted residual ``r (2W,)``, IRLS weights ``omega (2W,)``, and data cost."""
        # p_pred_np, p_obs_np: (W, 2)
        p_bar_p = 0.5 * (p_pred_np[:, 0] + p_pred_np[:, 1])
        p_bar_o = 0.5 * (p_obs_np[:, 0] + p_obs_np[:, 1])
        dp_p = p_pred_np[:, 0] - p_pred_np[:, 1]
        dp_o = p_obs_np[:, 0] - p_obs_np[:, 1]

        e_cm = p_bar_p - p_bar_o
        e_df = dp_p - dp_o
        r_cm = e_cm / self.sigma_cm
        r_df = e_df / self.sigma_diff
        r = np.concatenate([r_cm, r_df], axis=0)

        w_len = e_cm.shape[0]
        omega = np.ones(2 * w_len, dtype=np.float64)

        if self.huber_delta_cm is not None:
            abs_cm = np.abs(e_cm)
            d_cm = self.huber_delta_cm
            quad_cm = abs_cm <= d_cm
            omega[:w_len] = np.where(quad_cm, 1.0, d_cm / np.maximum(abs_cm, 1.0e-12))
            cost_cm = float(
                np.sum(
                    np.where(
                        quad_cm,
                        0.5 * (r_cm ** 2),
                        (d_cm / (self.sigma_cm ** 2)) * (abs_cm - 0.5 * d_cm),
                    )
                )
            )
        else:
            cost_cm = 0.5 * float(np.sum(r_cm ** 2))

        if self.huber_delta_diff is not None:
            abs_df = np.abs(e_df)
            d_df = self.huber_delta_diff
            quad_df = abs_df <= d_df
            omega[w_len:] = np.where(quad_df, 1.0, d_df / np.maximum(abs_df, 1.0e-12))
            cost_df = float(
                np.sum(
                    np.where(
                        quad_df,
                        0.5 * (r_df ** 2),
                        (d_df / (self.sigma_diff ** 2)) * (abs_df - 0.5 * d_df),
                    )
                )
            )
        else:
            cost_df = 0.5 * float(np.sum(r_df ** 2))

        return r, omega, cost_cm + cost_df

    @torch.no_grad()
    def _eval_batch_p_ends(
        self,
        theta_batch_np: np.ndarray,
        x_hist_norm_1: torch.Tensor,
        p0_1: torch.Tensor,
        u_fut_norm_1: torch.Tensor,
        h_eff: int,
        encoded_hist_1: Any,
    ) -> np.ndarray:
        """Evaluate ``B`` parameter candidates in one fused ``float32`` forward pass -> ``(B, W, 2)``.

        Decodes ``dP_ends`` in ``float32`` and adds ``P_0_ends`` in ``float64`` to eliminate
        catastrophic cancellation around ``~60 bar`` during finite-difference Jacobian builds.
        """
        bsz = int(theta_batch_np.shape[0])
        th_t = torch.tensor(theta_batch_np, dtype=torch.float32, device=self.device)
        th_n = self.normalizer.norm_theta(th_t).float()
        xh_b = x_hist_norm_1.expand(bsz, -1, -1)
        p0_b = p0_1.expand(bsz, -1)
        uf_b = u_fut_norm_1.expand(bsz, -1, -1)
        raw_model = unwrap_model(self.model)
        if hasattr(raw_model, "forward_p_ends"):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                dp_pred = raw_model.forward_p_ends(
                    xh_b,
                    p0_b,
                    uf_b,
                    th_n,
                    window_steps=h_eff,
                    encoded_hist=encoded_hist_1,
                    return_delta=True,
                )
            p0_f64 = p0_1[0].detach().cpu().numpy().astype(np.float64).reshape(1, 1, 2)
            return p0_f64 + dp_pred.detach().cpu().numpy().astype(np.float64)
        p_pred = forward_p_ends_truncated(
            self.model,
            xh_b,
            p0_b,
            uf_b,
            th_n,
            window_steps=h_eff,
            encoded_hist=encoded_hist_1,
        )
        return p_pred.detach().cpu().numpy().astype(np.float64)

    def _compute_batched_fd_jacobian(
        self,
        theta_k: np.ndarray,
        x_hist_norm_1: torch.Tensor,
        p0_1: torch.Tensor,
        u_fut_norm_1: torch.Tensor,
        p_obs_np: np.ndarray,
        h_eff: int,
        encoded_hist_1: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
        """Build ``r (2W,)``, ``omega (2W,)``, ``J (2W, 3)``, ``p_pred_0`` in 1 batched forward pass."""
        if self.central_fd:
            # bs=7: [theta_k, theta_k + d_j e_j, theta_k - d_j e_j]
            cands = np.empty((7, 3), dtype=np.float64)
            cands[0] = theta_k
            eff_spans = np.empty(3, dtype=np.float64)
            for j in range(3):
                tp = theta_k.copy()
                tm = theta_k.copy()
                tp[j] = min(self.theta_hi_np[j], theta_k[j] + self.fd_deltas[j])
                tm[j] = max(self.theta_lo_np[j], theta_k[j] - self.fd_deltas[j])
                cands[1 + j] = tp
                cands[4 + j] = tm
                eff_spans[j] = max(tp[j] - tm[j], 1.0e-8)
            p_batch = self._eval_batch_p_ends(
                cands, x_hist_norm_1, p0_1, u_fut_norm_1, h_eff, encoded_hist_1
            )
            r0, omega0, data_cost0 = self._residual_and_weights(p_batch[0], p_obs_np)
            J = np.empty((r0.shape[0], 3), dtype=np.float64)
            for j in range(3):
                rp, _, _ = self._residual_and_weights(p_batch[1 + j], p_obs_np)
                rm, _, _ = self._residual_and_weights(p_batch[4 + j], p_obs_np)
                J[:, j] = (rp - rm) / eff_spans[j]
            return p_batch[0], r0, omega0, J, data_cost0, 7
        else:
            # bs=4: [theta_k, theta_k +/- d_1 e_1, theta_k +/- d_2 e_2, theta_k +/- d_3 e_3]
            cands = np.empty((4, 3), dtype=np.float64)
            cands[0] = theta_k
            eff_steps = np.empty(3, dtype=np.float64)
            for j in range(3):
                t_pert = theta_k.copy()
                if theta_k[j] + self.fd_deltas[j] <= self.theta_hi_np[j]:
                    step = self.fd_deltas[j]
                else:
                    step = -self.fd_deltas[j]
                t_pert[j] = np.clip(theta_k[j] + step, self.theta_lo_np[j], self.theta_hi_np[j])
                eff_steps[j] = t_pert[j] - theta_k[j]
                if abs(eff_steps[j]) < 1.0e-9:
                    eff_steps[j] = self.fd_deltas[j]
                cands[1 + j] = t_pert
            p_batch = self._eval_batch_p_ends(
                cands, x_hist_norm_1, p0_1, u_fut_norm_1, h_eff, encoded_hist_1
            )
            r0, omega0, data_cost0 = self._residual_and_weights(p_batch[0], p_obs_np)
            J = np.empty((r0.shape[0], 3), dtype=np.float64)
            for j in range(3):
                rj, _, _ = self._residual_and_weights(p_batch[1 + j], p_obs_np)
                J[:, j] = (rj - r0) / eff_steps[j]
            return p_batch[0], r0, omega0, J, data_cost0, 4

    def _select_initial_theta(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        x_hist_norm_1: torch.Tensor,
        p0_1: torch.Tensor,
        u_fut_norm_1: torch.Tensor,
        p_obs_np: np.ndarray,
        h_eff: int,
        encoded_hist_1: Any,
        theta_anchor: np.ndarray,
        W_p: np.ndarray,
        is_cold_start: bool,
    ) -> Tuple[np.ndarray, float, int, int]:
        """Select initial ``theta_0`` (8-point batched Sobol screening on cold start)."""
        if (not is_cold_start) or self.n_cold_sobol <= 1:
            th0 = np.clip(
                self.nominal_prior if is_cold_start else self.theta_curr,
                self.theta_lo_np,
                self.theta_hi_np,
            )
            return th0, float("nan"), 0, 0

        grid = _sobol_cold_start_grid(
            self.n_cold_sobol, self.theta_lo_np, self.theta_hi_np, theta_anchor
        )
        p_batch = self._eval_batch_p_ends(
            grid, x_hist_norm_1, p0_1, u_fut_norm_1, h_eff, encoded_hist_1
        )
        best_idx = 0
        best_cost = float("inf")
        anchor_cost = float("inf")
        for idx in range(grid.shape[0]):
            _, _, d_cost = self._residual_and_weights(p_batch[idx], p_obs_np)
            diff = grid[idx] - theta_anchor
            p_cost = 0.5 * float(diff @ W_p @ diff)
            tot = d_cost + p_cost
            if idx == 0:
                anchor_cost = tot
            if tot < best_cost:
                best_cost = tot
                best_idx = idx
        return grid[best_idx].copy(), anchor_cost, int(grid.shape[0]), 1

    @torch.no_grad()
    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        xh_1 = _ensure_batched_f32(X_hist, 3, self.device)[:1]
        p0_1 = _ensure_batched_f32(P_0_ends, 2, self.device)[:1]
        uf_1 = _ensure_batched_f32(U_win, 3, self.device)[:1]
        po_1 = _ensure_batched_f32(P_obs_win, 3, self.device)[:1]
        h_eff = min(self.window_hours, int(po_1.shape[1]), int(uf_1.shape[1]))

        p_obs_np = po_1[0, :h_eff, :].detach().cpu().numpy().astype(np.float64)
        x_hist_norm_1 = self.normalizer.norm_x_hist(xh_1).float()
        u_fut_norm_1 = self.normalizer.norm_u_fut(uf_1).float()

        theta_anchor, W_p = self._get_arrival_cost_params(float(a_tau))

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        encoded_hist_1 = None
        if hasattr(self.model, "encode_history") and getattr(
            self.model, "can_cache_history_across_theta", True
        ):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                encoded_hist_1 = self.model.encode_history(x_hist_norm_1)

        theta_k, anchor_cost, n_feval, n_fwd = self._select_initial_theta(
            xh_1,
            p0_1,
            uf_1,
            po_1,
            x_hist_norm_1,
            p0_1,
            u_fut_norm_1,
            p_obs_np,
            h_eff,
            encoded_hist_1,
            theta_anchor,
            W_p,
            is_cold_start,
        )

        lam = float(self.lm_lambda_init)
        cost_init: Optional[float] = anchor_cost if math.isfinite(anchor_cost) else None
        converged = False
        n_iter_done = 0
        need_jac = True

        p_pred_k: Optional[np.ndarray] = None
        r_k: Optional[np.ndarray] = None
        omega_k: Optional[np.ndarray] = None
        J_k: Optional[np.ndarray] = None
        cost_k: float = float("inf")

        for k in range(self.max_iter):
            n_iter_done = k + 1
            if need_jac or J_k is None or r_k is None or omega_k is None:
                p_pred_k, r_k, omega_k, J_k, d_cost_k, batch_evals = (
                    self._compute_batched_fd_jacobian(
                        theta_k,
                        x_hist_norm_1,
                        p0_1,
                        u_fut_norm_1,
                        p_obs_np,
                        h_eff,
                        encoded_hist_1,
                    )
                )
                n_feval += batch_evals
                n_fwd += 1
                diff_k = theta_k - theta_anchor
                cost_k = d_cost_k + 0.5 * float(diff_k @ W_p @ diff_k)
                if cost_init is None:
                    cost_init = cost_k

            # Damped 3x3 Gauss-Newton normal equations (SPEC-CAL-BENCH-V1.0 §4.3 eq. 3)
            JtO = J_k.T * omega_k[None, :]  # (3, 2W)
            H_gn = JtO @ J_k + W_p
            g_vec = JtO @ r_k + W_p @ (theta_k - theta_anchor)

            diag_damp = np.diag(np.maximum(np.diag(H_gn), 0.0) + 1.0e-6)
            A_sys = H_gn + lam * diag_damp
            try:
                delta_theta = np.linalg.solve(A_sys, -g_vec)
            except np.linalg.LinAlgError:
                delta_theta = np.linalg.lstsq(A_sys + 1.0e-5 * np.eye(3), -g_vec, rcond=None)[0]

            if not np.all(np.isfinite(delta_theta)):
                lam = min(lam * 5.0, self.lm_lambda_max)
                need_jac = False
                continue

            theta_cand = np.clip(theta_k + delta_theta, self.theta_lo_np, self.theta_hi_np)
            actual_step = theta_cand - theta_k
            step_inf = float(np.max(np.abs(actual_step)))
            if step_inf < self.step_tol:
                converged = True
                break

            # Evaluate candidate (1 single bs=1 forward pass)
            p_cand = self._eval_batch_p_ends(
                theta_cand.reshape(1, 3),
                x_hist_norm_1,
                p0_1,
                u_fut_norm_1,
                h_eff,
                encoded_hist_1,
            )[0]
            n_feval += 1
            n_fwd += 1
            r_cand, omega_cand, d_cost_cand = self._residual_and_weights(p_cand, p_obs_np)
            diff_cand = theta_cand - theta_anchor
            cost_cand = d_cost_cand + 0.5 * float(diff_cand @ W_p @ diff_cand)

            # Predicted quadratic decrease for gain ratio rho_k
            pred_red = -float(g_vec @ actual_step) - 0.5 * float(actual_step @ H_gn @ actual_step)
            actual_red = cost_k - cost_cand
            rho_k = actual_red / max(abs(pred_red), 1.0e-12) if actual_red > 0.0 else -1.0

            if rho_k > 0.0 and cost_cand < cost_k:
                rel_red = actual_red / max(abs(cost_k), 1.0)
                theta_k = theta_cand
                p_pred_k = p_cand
                r_k = r_cand
                omega_k = omega_cand
                cost_k = cost_cand
                lam = max(lam / 3.0, self.lm_lambda_min)
                need_jac = True
                if step_inf < self.step_tol or (rel_red < 1.0e-5 and step_inf < 1.0e-3):
                    converged = True
                    break
            else:
                lam = min(lam * 5.0, self.lm_lambda_max)
                need_jac = False
                if lam >= self.lm_lambda_max:
                    # Trust-region collapsed to stationary point (no further decrease possible)
                    converged = True
                    break

        # Refresh final Jacobian at accepted solution if needed for Fisher propagation
        if need_jac and isinstance(self, BatchedLMFisherCalibrator):
            p_pred_k, r_k, omega_k, J_k, d_cost_k, batch_evals = self._compute_batched_fd_jacobian(
                theta_k,
                x_hist_norm_1,
                p0_1,
                u_fut_norm_1,
                p_obs_np,
                h_eff,
                encoded_hist_1,
            )
            n_feval += batch_evals
            n_fwd += 1
            diff_k = theta_k - theta_anchor
            cost_k = d_cost_k + 0.5 * float(diff_k @ W_p @ diff_k)

        assert p_pred_k is not None and J_k is not None and omega_k is not None
        cov_post = self._post_converge_hook(theta_k, J_k, omega_k, W_p)

        _sync_if_cuda(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        # Innovations (obs - pred) for CUSUM monitoring
        p_bar_p = 0.5 * (p_pred_k[:, 0] + p_pred_k[:, 1])
        p_bar_o = 0.5 * (p_obs_np[:, 0] + p_obs_np[:, 1])
        innov_cm = (p_bar_o - p_bar_p).astype(np.float32)
        innov_df = ((p_obs_np[:, 0] - p_obs_np[:, 1]) - (p_pred_k[:, 0] - p_pred_k[:, 1])).astype(
            np.float32
        )

        hit_max = (not converged) and (n_iter_done >= self.max_iter)
        clipped = self._is_at_bounds(theta_k)

        return CalibrationStepResult(
            theta_hat=theta_k.copy(),
            theta_cov=cov_post,
            cost_init=float(cost_init if cost_init is not None else cost_k),
            cost_final=float(cost_k),
            n_iter=int(n_iter_done),
            n_feval=int(n_feval),
            n_forward_passes=int(n_fwd),
            wall_ms=float(wall_ms),
            converged=bool(converged),
            hit_max_iter=bool(hit_max),
            clipped_at_bounds=bool(clipped),
            innovations_cm=innov_cm,
            innovations_diff=innov_df,
            jacobian_final=J_k.copy(),
        )


# ---------------------------------------------------------------------------
# M3: Batched LM with Recursive 3x3 Fisher Information Arrival Cost
# ---------------------------------------------------------------------------


class BatchedLMFisherCalibrator(BatchedLMStaticCalibrator):
    """``M3`` (``lm_fisher_recursive``): Primary contender with recursive Fisher arrival cost.

    Propagates arrival precision via prior-preserving exponential forgetting:
        W_{p,t+1} = clip_eig(gamma * W_{p,t} + (1 - gamma) * W_{p,0} + J^T Omega J,
                             lambda_min_info, lambda_max_info)
    so zero-curvature directions (``k_c`` on calm holds) strictly preserve prior precision
    while observable directions accumulate multi-day Fisher Information without lock-up.
    """

    method_id: str = "M3"
    name: str = "lm_fisher_recursive"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        gamma: float = 0.90,
        lambda_min_info: float = 0.25,
        lambda_max_info: float = 1.0e4,
        info_scale: float = 0.25,
        **kwargs: Any,
    ) -> None:
        self.gamma = float(gamma)
        self.lambda_min_info = float(lambda_min_info)
        self.lambda_max_info = float(lambda_max_info)
        # Overlap discounting factor for rolling 12h shifts over 48h windows (12/48 = 0.25)
        self.info_scale = float(info_scale)
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            **kwargs,
        )

    def reset(self, theta_prior: np.ndarray, cov_prior: np.ndarray) -> None:
        super().reset(theta_prior, cov_prior)
        cov_spd = clip_symmetric_eigenvalues(self.nominal_cov, 1.0e-6, 1.0e4)
        self.W_p0 = clip_symmetric_eigenvalues(
            np.linalg.inv(cov_spd), self.lambda_min_info, self.lambda_max_info
        )
        self.W_p = self.W_p0.copy()
        self.theta_anchor = self.nominal_prior.copy()

    def _get_arrival_cost_params(self, a_tau: float) -> Tuple[np.ndarray, np.ndarray]:
        return self.theta_anchor.copy(), self.W_p.copy()

    def update_fisher_precision(
        self,
        J_final: np.ndarray,
        omega_final: Optional[np.ndarray] = None,
        *,
        info_scale: Optional[float] = None,
    ) -> np.ndarray:
        """Apply one recursive Fisher Information update and enforce ``[lambda_min, lambda_max]``."""
        J_np = np.asarray(J_final, dtype=np.float64)
        if omega_final is None:
            fisher_obs = J_np.T @ J_np
        else:
            w = np.asarray(omega_final, dtype=np.float64).reshape(-1)
            fisher_obs = (J_np.T * w[None, :]) @ J_np
        scale = self.info_scale if info_scale is None else float(info_scale)
        W_raw = (
            self.gamma * self.W_p
            + (1.0 - self.gamma) * self.W_p0
            + scale * fisher_obs
        )
        self.W_p = clip_symmetric_eigenvalues(W_raw, self.lambda_min_info, self.lambda_max_info)
        return self.W_p.copy()

    def _post_converge_hook(
        self,
        theta_hat: np.ndarray,
        J_final: np.ndarray,
        omega_final: np.ndarray,
        W_p_used: np.ndarray,
    ) -> np.ndarray:
        self.theta_curr = theta_hat.copy()
        self.theta_anchor = theta_hat.copy()
        W_next = self.update_fisher_precision(J_final, omega_final)
        cov_post = np.linalg.inv(W_next)
        self.cov_curr = 0.5 * (cov_post + cov_post.T)
        return self.cov_curr.copy()


# ---------------------------------------------------------------------------
# M4: Extended-Window Batched Fisher LM (W in {72h, 96h})
# ---------------------------------------------------------------------------


class BatchedLMExtendedWindowCalibrator(BatchedLMFisherCalibrator):
    """``M4`` (``lm_extended_window``): Recursive Fisher LM with extended ``72h``/``96h`` window."""

    method_id: str = "M4"
    name: str = "lm_extended_window"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 96,
        gamma: float = 0.90,
        info_scale: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        eff_scale = (
            float(info_scale)
            if info_scale is not None
            else min(0.25, 12.0 / max(float(window_hours), 12.0))
        )
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=int(window_hours),
            gamma=gamma,
            info_scale=eff_scale,
            **kwargs,
        )
        if int(window_hours) != 96:
            self.name = f"lm_extended_window_{int(window_hours)}h"


# ---------------------------------------------------------------------------
# M5: Huber / IRLS Robust Batched Fisher LM
# ---------------------------------------------------------------------------


class BatchedLMHuberCalibrator(BatchedLMFisherCalibrator):
    """``M5`` (``lm_huber_robust``): IRLS Huber-reweighted Batched Fisher LM."""

    method_id: str = "M5"
    name: str = "lm_huber_robust"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        gamma: float = 0.90,
        huber_delta_cm: float = 0.20,
        huber_delta_diff: float = 0.20,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            gamma=gamma,
            huber_delta_cm=float(huber_delta_cm),
            huber_delta_diff=float(huber_delta_diff),
            **kwargs,
        )


# ---------------------------------------------------------------------------
# M6: Single-Pass Batched Unscented Kalman Filter (UKF, bs=7 Sigma Points)
# ---------------------------------------------------------------------------


class UKFSigmaPointCalibrator(BaseOnlineCalibrator):
    """``M6`` (``ukf_sigma_point``): Derivative-free 7-sigma-point UKF in 1 GPU forward pass."""

    method_id: str = "M6"
    name: str = "ukf_sigma_point"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        sigma_cm: float = 0.15,
        sigma_diff: float = 0.15,
        process_noise_std: Tuple[float, float, float] = (5.0e-3, 1.5e-3, 2.5e-2),
        ukf_alpha: float = 0.6,
        ukf_beta: float = 2.0,
        ukf_kappa: float = 1.0,
        cov_min_eig: float = 1.0e-5,
        cov_max_eig: float = 2.0,
        theta_bounds: Sequence[Tuple[float, float]] = THETA_BOUNDS,
        theta_prior: Sequence[float] = THETA_PRIOR_MEAN,
        cov_prior: Optional[np.ndarray] = None,
        pvt_table: Optional[TorchPVTTable] = None,
    ) -> None:
        self.sigma_cm = max(float(sigma_cm), 1.0e-3)
        self.sigma_diff = max(float(sigma_diff), 1.0e-3)
        self.Q = np.diag(np.asarray(process_noise_std, dtype=np.float64) ** 2)
        self.ukf_alpha = float(ukf_alpha)
        self.ukf_beta = float(ukf_beta)
        self.ukf_kappa = float(ukf_kappa)
        self.cov_min_eig = float(cov_min_eig)
        self.cov_max_eig = float(cov_max_eig)
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            theta_bounds=theta_bounds,
            theta_prior=theta_prior,
            cov_prior=cov_prior,
            pvt_table=pvt_table,
        )

    def _sigma_points_and_weights(
        self, mean: np.ndarray, cov: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = 3
        lam = (self.ukf_alpha ** 2) * (n + self.ukf_kappa) - n
        scale = max(n + lam, 1.0e-3)
        cov_spd = clip_symmetric_eigenvalues(cov, self.cov_min_eig, self.cov_max_eig)
        L = np.linalg.cholesky(scale * cov_spd)

        pts = np.empty((2 * n + 1, n), dtype=np.float64)
        pts[0] = np.clip(mean, self.theta_lo_np, self.theta_hi_np)
        for i in range(n):
            pts[1 + i] = np.clip(mean + L[:, i], self.theta_lo_np, self.theta_hi_np)
            pts[1 + n + i] = np.clip(mean - L[:, i], self.theta_lo_np, self.theta_hi_np)

        wm = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
        wc = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
        wm[0] = lam / scale
        wc[0] = lam / scale + (1.0 - self.ukf_alpha ** 2 + self.ukf_beta)
        # Ensure strictly positive covariance weights so S stays guaranteed SPD
        if wc[0] <= 0.0:
            wc = np.maximum(wc, 1.0e-4)
            wc = wc / np.sum(wc)
        return pts, wm, wc

    def _effective_measurement_cov_diag(
        self,
        r_diag: np.ndarray,
        innov_pre: np.ndarray,
        h_eff: int,
    ) -> np.ndarray:
        """Return effective diagonal measurement noise covariance ``R_eff`` (Gaussian identity in M6)."""
        return r_diag

    @torch.no_grad()
    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        xh_1 = _ensure_batched_f32(X_hist, 3, self.device)[:1]
        p0_1 = _ensure_batched_f32(P_0_ends, 2, self.device)[:1]
        uf_1 = _ensure_batched_f32(U_win, 3, self.device)[:1]
        po_1 = _ensure_batched_f32(P_obs_win, 3, self.device)[:1]
        h_eff = min(self.window_hours, int(po_1.shape[1]), int(uf_1.shape[1]))

        p_obs_np = po_1[0, :h_eff, :].detach().cpu().numpy().astype(np.float64)
        y_obs = np.concatenate(
            [
                0.5 * (p_obs_np[:, 0] + p_obs_np[:, 1]),
                p_obs_np[:, 0] - p_obs_np[:, 1],
            ],
            axis=0,
        )

        x_hist_norm_1 = self.normalizer.norm_x_hist(xh_1).float()
        u_fut_norm_1 = self.normalizer.norm_u_fut(uf_1).float()

        # Time update (predict)
        theta_pred = self.nominal_prior.copy() if is_cold_start else self.theta_curr.copy()
        P_pred = (
            self.nominal_cov.copy()
            if is_cold_start
            else clip_symmetric_eigenvalues(self.cov_curr + self.Q, self.cov_min_eig, self.cov_max_eig)
        )

        sigma_pts, wm, wc = self._sigma_points_and_weights(theta_pred, P_pred)

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        encoded_hist_1 = None
        if hasattr(self.model, "encode_history") and getattr(
            self.model, "can_cache_history_across_theta", True
        ):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                encoded_hist_1 = self.model.encode_history(x_hist_norm_1)

        # Single batch_size=7 forward pass covering all 2P+1 sigma points
        bsz = int(sigma_pts.shape[0])
        th_t = torch.tensor(sigma_pts, dtype=torch.float32, device=self.device)
        th_n = self.normalizer.norm_theta(th_t).float()
        p_batch_t = forward_p_ends_truncated(
            self.model,
            x_hist_norm_1.expand(bsz, -1, -1),
            p0_1.expand(bsz, -1),
            u_fut_norm_1.expand(bsz, -1, -1),
            th_n,
            window_steps=h_eff,
            encoded_hist=encoded_hist_1,
        )
        p_batch = p_batch_t.detach().cpu().numpy().astype(np.float64)  # (7, W, 2)

        # Stack observation vectors Y: (7, 2W)
        y_cm = 0.5 * (p_batch[:, :, 0] + p_batch[:, :, 1])
        y_df = p_batch[:, :, 0] - p_batch[:, :, 1]
        Y = np.concatenate([y_cm, y_df], axis=1)  # (7, 2W)

        y_mean = wm @ Y  # (2W,)
        dY = Y - y_mean[None, :]  # (7, 2W)
        dX = sigma_pts - theta_pred[None, :]  # (7, 3)

        # Measurement noise variance inflated mildly for overlapping 12h rolling windows
        r_diag = np.concatenate(
            [
                np.full(h_eff, (self.sigma_cm ** 2) * 2.0, dtype=np.float64),
                np.full(h_eff, (self.sigma_diff ** 2) * 2.0, dtype=np.float64),
            ]
        )
        innov_pre = y_obs - y_mean
        r_eff_diag = self._effective_measurement_cov_diag(r_diag, innov_pre, h_eff)
        S = (dY.T * wc[None, :]) @ dY + np.diag(r_eff_diag)  # (2W, 2W) SPD
        P_xy = (dX.T * wc[None, :]) @ dY  # (3, 2W)

        # Solve K = P_xy @ S^{-1} via Cholesky / linear solve on S^T
        S_sym = 0.5 * (S + S.T)
        try:
            K = np.linalg.solve(S_sym, P_xy.T).T  # (3, 2W)
        except np.linalg.LinAlgError:
            K = np.linalg.lstsq(S_sym + 1.0e-6 * np.eye(S_sym.shape[0]), P_xy.T, rcond=None)[0].T

        theta_upd = np.clip(theta_pred + K @ innov_pre, self.theta_lo_np, self.theta_hi_np)
        P_upd = clip_symmetric_eigenvalues(
            P_pred - K @ S_sym @ K.T,
            self.cov_min_eig,
            self.cov_max_eig,
        )

        # Costs (weighted residual norm before vs. linearized after)
        inv_r_std = np.concatenate(
            [
                np.full(h_eff, 1.0 / self.sigma_cm, dtype=np.float64),
                np.full(h_eff, 1.0 / self.sigma_diff, dtype=np.float64),
            ]
        )
        cost_init = 0.5 * float(np.sum(((Y[0] - y_obs) * inv_r_std) ** 2))

        # Approximate post-update residual via first-order sigma-point regression (zero extra forward pass!)
        # Or exact single forward pass only if needed; here we keep UKF strictly 1 single bs=7 forward pass!
        d_theta = theta_upd - theta_pred
        # Linearized y_post = y_mean + P_yx P_pred^{-1} d_theta
        try:
            y_post = y_mean + P_xy.T @ np.linalg.solve(P_pred, d_theta)
        except np.linalg.LinAlgError:
            y_post = y_mean
        innov_post = y_obs - y_post
        cost_final = 0.5 * float(np.sum((innov_post * inv_r_std) ** 2))

        _sync_if_cuda(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        self.theta_curr = theta_upd.copy()
        self.cov_curr = P_upd.copy()

        return CalibrationStepResult(
            theta_hat=theta_upd.copy(),
            theta_cov=P_upd.copy(),
            cost_init=float(cost_init),
            cost_final=float(cost_final),
            n_iter=1,
            n_feval=bsz,
            n_forward_passes=1,
            wall_ms=float(wall_ms),
            converged=bool(np.all(np.isfinite(theta_upd))),
            hit_max_iter=False,
            clipped_at_bounds=bool(self._is_at_bounds(theta_upd)),
            innovations_cm=innov_post[:h_eff].astype(np.float32),
            innovations_diff=innov_post[h_eff:].astype(np.float32),
        )


# ---------------------------------------------------------------------------
# M6_huber: Huber-Inflated Single-Pass Sigma-Point UKF (SPEC-SURROGATE-CALIB-V2.2 §3.1)
# ---------------------------------------------------------------------------


class HuberUKFSigmaPointCalibrator(UKFSigmaPointCalibrator):
    """``M6_huber`` (``ukf_huber_sigma_point``): Outlier-immune single-pass Huber-inflated UKF.

    Computes element-wise Huber weights on channel-scaled predicted innovations
    ``v_i = (y_obs - y_pred)_i / sigma_i``:
        w_i = min(1.0, huber_delta / max(|v_i|, 1e-8)),   huber_delta = 2.0 (2 sigma)
    and inflates the diagonal measurement covariance ``R_eff,ii = R_ii / w_i``
    prior to solving the Kalman gain ``K = P_{theta,y} (P_{yy} + R_eff)^{-1}``.
    """

    method_id: str = "M6_huber"
    name: str = "ukf_huber_sigma_point"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        huber_delta: float = 2.0,
        **kwargs: Any,
    ) -> None:
        self.huber_delta = max(float(huber_delta), 1.0e-3)
        super().__init__(model, normalizer, device, **kwargs)

    def _effective_measurement_cov_diag(
        self,
        r_diag: np.ndarray,
        innov_pre: np.ndarray,
        h_eff: int,
    ) -> np.ndarray:
        scales = np.concatenate(
            [
                np.full(h_eff, self.sigma_cm, dtype=np.float64),
                np.full(h_eff, self.sigma_diff, dtype=np.float64),
            ]
        )
        v_norm = innov_pre / scales
        w_huber = np.minimum(1.0, self.huber_delta / np.maximum(np.abs(v_norm), 1.0e-8))
        return r_diag / np.maximum(w_huber, 1.0e-6)


# ---------------------------------------------------------------------------
# M6_iukf: Iterated Huber-UKF with Haaland Warm Start (SPEC-PIPETWIN-V2.3-FINAL §2.3)
# ---------------------------------------------------------------------------


def _clip_psd_matrix(mat: np.ndarray) -> np.ndarray:
    """Symmetrize a matrix and clamp eigenvalues >= 0 onto the PSD cone."""
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, 0.0)
    out = (eigvecs * clipped[None, :]) @ eigvecs.T
    return 0.5 * (out + out.T)


class IteratedHuberUKFCalibrator(HuberUKFSigmaPointCalibrator):
    """``M6_iukf`` (``ukf_iterated_huber_sigma_point``): Prior-anchored Iterated Huber-UKF.

    Combines an optional analytical Haaland/EOS warm start on cold-start origins
    with clipped-sigma-point statistical linear regression, an ``O(W)`` rank-3
    Woodbury / Information-Form update (single ``3x3`` linear solve per pass),
    prior-preserving recursive covariance forgetting, Huber measurement-covariance
    inflation, and cost-monotone damping.
    """

    method_id: str = "M6_iukf"
    name: str = "ukf_iterated_huber_sigma_point"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        sigma_cm: float = 0.06,
        sigma_diff: float = 0.08,
        n_ukf_iters: int = 2,
        n_cold_iters: Optional[int] = None,
        huber_delta: float = 2.5,
        cov_forget: float = 0.90,
        info_scale: float = 0.35,
        cold_info_scale: float = 0.25,
        prior_preserving_forget: bool = True,
        ukf_alpha: float = 0.20,
        use_haaland_warm_start: bool = True,
        damping_alpha: float = 0.5,
        step_tol: float = 1.0e-4,
        **kwargs: Any,
    ) -> None:
        self.n_ukf_iters = max(1, int(n_ukf_iters))
        self.n_cold_iters = (
            max(3, self.n_ukf_iters) if n_cold_iters is None else max(1, int(n_cold_iters))
        )
        self.cov_forget = float(np.clip(float(cov_forget), 0.10, 1.0))
        self.info_scale = float(np.clip(float(info_scale), 0.05, 1.0))
        self.cold_info_scale = float(np.clip(float(cold_info_scale), 0.05, 1.0))
        self.prior_preserving_forget = bool(prior_preserving_forget)
        self.use_haaland_warm_start = bool(use_haaland_warm_start)
        self.damping_alpha = float(np.clip(float(damping_alpha), 0.05, 1.0))
        self.step_tol = max(float(step_tol), 0.0)
        super().__init__(
            model,
            normalizer,
            device,
            sigma_cm=sigma_cm,
            sigma_diff=sigma_diff,
            huber_delta=huber_delta,
            ukf_alpha=ukf_alpha,
            **kwargs,
        )

    @torch.no_grad()
    def _eval_sigma_batch(
        self,
        sigma_pts: np.ndarray,
        x_hist_norm_1: torch.Tensor,
        p0_1: torch.Tensor,
        u_fut_norm_1: torch.Tensor,
        h_eff: int,
        encoded_hist_1: Any,
    ) -> np.ndarray:
        """Evaluate sigma points in one ``float32`` forward pass, adding ``P_0`` in ``float64``."""
        bsz = int(sigma_pts.shape[0])
        th_t = torch.tensor(sigma_pts, dtype=torch.float32, device=self.device)
        th_n = self.normalizer.norm_theta(th_t).float()
        xh_b = x_hist_norm_1.expand(bsz, -1, -1)
        p0_b = p0_1.expand(bsz, -1)
        uf_b = u_fut_norm_1.expand(bsz, -1, -1)
        raw_model = unwrap_model(self.model)
        if hasattr(raw_model, "forward_p_ends"):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                dp_pred = raw_model.forward_p_ends(
                    xh_b,
                    p0_b,
                    uf_b,
                    th_n,
                    window_steps=h_eff,
                    encoded_hist=encoded_hist_1,
                    return_delta=True,
                )
            p0_f64 = p0_1[0].detach().cpu().numpy().astype(np.float64).reshape(1, 1, 2)
            return p0_f64 + dp_pred.detach().cpu().numpy().astype(np.float64)
        p_batch_t = forward_p_ends_truncated(
            self.model,
            xh_b,
            p0_b,
            uf_b,
            th_n,
            window_steps=h_eff,
            encoded_hist=encoded_hist_1,
        )
        return p_batch_t.detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def update(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        a_tau: float,
        is_cold_start: bool,
    ) -> CalibrationStepResult:
        xh_1 = _ensure_batched_f32(X_hist, 3, self.device)[:1]
        p0_1 = _ensure_batched_f32(P_0_ends, 2, self.device)[:1]
        uf_1 = _ensure_batched_f32(U_win, 3, self.device)[:1]
        po_1 = _ensure_batched_f32(P_obs_win, 3, self.device)[:1]
        h_eff = min(self.window_hours, int(po_1.shape[1]), int(uf_1.shape[1]))

        p_obs_np = po_1[0, :h_eff, :].detach().cpu().numpy().astype(np.float64)
        y_obs = np.concatenate(
            [
                0.5 * (p_obs_np[:, 0] + p_obs_np[:, 1]),
                p_obs_np[:, 0] - p_obs_np[:, 1],
            ],
            axis=0,
        )

        x_hist_norm_1 = self.normalizer.norm_x_hist(xh_1).float()
        u_fut_norm_1 = self.normalizer.norm_u_fut(uf_1).float()

        # Bayesian prior stays anchored at (nominal_prior, nominal_cov) on cold start;
        # warm starts apply recursive covariance forgetting so early noisy origins do not lock up.
        theta_pred = self.nominal_prior.copy() if is_cold_start else self.theta_curr.copy()
        if is_cold_start:
            P_pred_raw = self.nominal_cov.copy()
        elif self.prior_preserving_forget:
            cov_c_spd = clip_symmetric_eigenvalues(
                self.cov_curr, self.cov_min_eig, self.cov_max_eig
            )
            cov_0_spd = clip_symmetric_eigenvalues(
                self.nominal_cov, self.cov_min_eig, self.cov_max_eig
            )
            W_pred = self.cov_forget * np.linalg.inv(cov_c_spd) + (
                1.0 - self.cov_forget
            ) * np.linalg.inv(cov_0_spd)
            W_pred_sym = 0.5 * (W_pred + W_pred.T)
            try:
                P_pred_raw = np.linalg.inv(W_pred_sym) + self.Q
            except np.linalg.LinAlgError:
                P_pred_raw = np.linalg.pinv(W_pred_sym) + self.Q
        else:
            P_pred_raw = self.cov_curr / self.cov_forget + self.Q

        P_pred = clip_symmetric_eigenvalues(P_pred_raw, self.cov_min_eig, self.cov_max_eig)
        try:
            P_pred_inv = np.linalg.inv(P_pred)
        except np.linalg.LinAlgError:
            P_pred_inv = np.linalg.pinv(P_pred)

        r_diag = np.concatenate(
            [
                np.full(h_eff, (self.sigma_cm ** 2) * 2.0, dtype=np.float64),
                np.full(h_eff, (self.sigma_diff ** 2) * 2.0, dtype=np.float64),
            ]
        )
        r_std = np.sqrt(r_diag)

        def _huber_map_obj(y_vec: np.ndarray, th_vec: np.ndarray) -> float:
            u = (y_obs - y_vec) / r_std
            abs_u = np.abs(u)
            d = self.huber_delta
            data_loss = float(
                np.sum(np.where(abs_u <= d, 0.5 * (u ** 2), d * (abs_u - 0.5 * d)))
            )
            d_th = th_vec - theta_pred
            prior_loss = 0.5 * float(d_th @ P_pred_inv @ d_th)
            return data_loss + prior_loss

        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        if is_cold_start and self.use_haaland_warm_start:
            theta_iter = estimate_physics_warm_start(
                xh_1,
                p0_1,
                uf_1[:, :h_eff, :],
                po_1[:, :h_eff, :],
                self.pvt_table,
                theta_prior=self.nominal_prior,
                theta_bounds=list(zip(self.theta_lo_np.tolist(), self.theta_hi_np.tolist())),
            )
        else:
            theta_iter = theta_pred.copy()
        theta_iter = np.clip(theta_iter, self.theta_lo_np, self.theta_hi_np)

        encoded_hist_1 = None
        if hasattr(self.model, "encode_history") and getattr(
            self.model, "can_cache_history_across_theta", True
        ):
            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                encoded_hist_1 = self.model.encode_history(x_hist_norm_1)

        n_iters_max = self.n_cold_iters if is_cold_start else self.n_ukf_iters
        eff_info_scale = self.cold_info_scale if is_cold_start else self.info_scale
        spans = np.maximum(self.theta_span_np, 1.0e-8)
        iters_run = 0
        cost_init: Optional[float] = None
        cost_best = float("inf")
        theta_best = theta_iter.copy()
        P_post_best = P_pred.copy()
        y0_best: Optional[np.ndarray] = None
        H_best: Optional[np.ndarray] = None

        theta_upd = theta_iter.copy()
        P_post_use = P_pred.copy()
        y0_use: Optional[np.ndarray] = None
        H_use: Optional[np.ndarray] = None
        theta_center = theta_iter.copy()

        for k in range(n_iters_max):
            if k == 0:
                P_spread_spd = P_pred
            else:
                P_spread_spd = clip_symmetric_eigenvalues(
                    max(0.5 ** k, 0.25) * P_pred,
                    self.cov_min_eig,
                    self.cov_max_eig,
                )
            sigma_pts, _wm, wc = self._sigma_points_and_weights(theta_iter, P_spread_spd)
            p_batch = self._eval_sigma_batch(
                sigma_pts, x_hist_norm_1, p0_1, u_fut_norm_1, h_eff, encoded_hist_1
            )
            iters_run += 1

            y_cm = 0.5 * (p_batch[:, :, 0] + p_batch[:, :, 1])
            y_df = p_batch[:, :, 0] - p_batch[:, :, 1]
            Y = np.concatenate([y_cm, y_df], axis=1)  # (7, 2W)
            y_0 = Y[0]

            # Exact weighted local statistical linearization using actual (box-clipped) sigma points
            dX0 = sigma_pts[1:] - sigma_pts[0:1]  # (6, 3)
            dY0 = Y[1:] - Y[0:1]  # (6, 2W)
            w_off = wc[1:]  # (6,)
            P_xx_act = (dX0.T * w_off[None, :]) @ dX0  # (3, 3)
            P_xy_act = (dX0.T * w_off[None, :]) @ dY0  # (3, 2W)
            P_xx_spd = clip_symmetric_eigenvalues(P_xx_act, 1.0e-10, 1.0e6)
            try:
                H = np.linalg.solve(P_xx_spd, P_xy_act).T  # (2W, 3)
            except np.linalg.LinAlgError:
                H = (np.linalg.pinv(P_xx_spd) @ P_xy_act).T

            # O(W) diagonal linearization residual variance (eliminates dense (2W, 2W) eigvalsh/solve)
            res_lin = dY0 - dX0 @ H.T  # (6, 2W)
            sigma_lin_diag = np.maximum(np.sum((res_lin ** 2) * w_off[:, None], axis=0), 0.0)

            innov0 = y_obs - y_0
            r_eff_diag = self._effective_measurement_cov_diag(r_diag, innov0, h_eff)

            # Exact rank-3 Woodbury / Information-Form Gauss-Newton update (single 3x3 solve)
            d_inv = 1.0 / np.maximum(r_eff_diag + sigma_lin_diag, 1.0e-8)  # (2W,)
            HtD = H.T * d_inv[None, :]  # (3, 2W)
            F_obs = HtD @ H  # (3, 3)
            Info = P_pred_inv + F_obs
            Info_sym = 0.5 * (Info + Info.T)

            innov_lin = innov0 + H @ (theta_iter - theta_pred)
            rhs = HtD @ innov_lin  # (3,)
            try:
                d_theta = np.linalg.solve(Info_sym, rhs)
            except np.linalg.LinAlgError:
                d_theta = np.linalg.lstsq(Info_sym + 1.0e-6 * np.eye(3), rhs, rcond=None)[0]
            theta_cand = np.clip(theta_pred + d_theta, self.theta_lo_np, self.theta_hi_np)

            Info_cov = P_pred_inv + eff_info_scale * F_obs
            Info_cov_sym = 0.5 * (Info_cov + Info_cov.T)
            try:
                P_post_raw = np.linalg.inv(Info_cov_sym)
            except np.linalg.LinAlgError:
                P_post_raw = np.linalg.pinv(Info_cov_sym)
            P_post = clip_symmetric_eigenvalues(P_post_raw, self.cov_min_eig, self.cov_max_eig)

            cost_k = _huber_map_obj(y_0, theta_iter)
            if cost_init is None:
                cost_init = cost_k

            if k == 0 or cost_k <= cost_best:
                cost_best = cost_k
                theta_best = theta_iter.copy()
                P_post_best = P_post.copy()
                y0_best = y_0.copy()
                H_best = H.copy()
                theta_next = theta_cand
                improved = True
            else:
                theta_next = np.clip(
                    theta_best + self.damping_alpha * (theta_cand - theta_best),
                    self.theta_lo_np,
                    self.theta_hi_np,
                )
                improved = False

            norm_step = float(np.linalg.norm((theta_next - theta_iter) / spans))
            if norm_step < self.step_tol or k == n_iters_max - 1:
                if improved:
                    theta_upd = theta_next
                    P_post_use = P_post
                    y0_use = y_0
                    H_use = H
                    theta_center = theta_iter
                else:
                    theta_upd = theta_best.copy()
                    P_post_use = P_post_best
                    y0_use = y0_best
                    H_use = H_best
                    theta_center = theta_best
                break

            theta_iter = theta_next

        assert y0_use is not None and H_use is not None
        P_upd = P_post_use
        y_post = y0_use + H_use @ (theta_upd - theta_center)
        innov_post = y_obs - y_post
        cost_final = _huber_map_obj(y_post, theta_upd)

        _sync_if_cuda(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        self.theta_curr = theta_upd.copy()
        self.cov_curr = P_upd.copy()

        return CalibrationStepResult(
            theta_hat=theta_upd.copy(),
            theta_cov=P_upd.copy(),
            cost_init=float(cost_init if cost_init is not None else cost_final),
            cost_final=float(cost_final),
            n_iter=int(iters_run),
            n_feval=int(7 * iters_run),
            n_forward_passes=int(iters_run),
            wall_ms=float(wall_ms),
            converged=bool(np.all(np.isfinite(theta_upd))),
            hit_max_iter=False,
            clipped_at_bounds=bool(self._is_at_bounds(theta_upd)),
            innovations_cm=innov_post[:h_eff].astype(np.float32),
            innovations_diff=innov_post[h_eff:].astype(np.float32),
        )


# ---------------------------------------------------------------------------
# M7: Physics-Guided Warm Start (Weymouth + EOS) + Robust Fisher LM (M5)
# ---------------------------------------------------------------------------


class HybridPhysicsWarmLMCalibrator(BatchedLMHuberCalibrator):
    """``M7`` (``hybrid_physics_warm_lm``): Physics-guided warm start refined by ``M5`` (5 steps)."""

    method_id: str = "M7"
    name: str = "hybrid_physics_warm_lm"

    def __init__(
        self,
        model: Any,
        normalizer: Any,
        device: torch.device,
        *,
        window_hours: int = 48,
        max_iter: int = 5,
        gamma: float = 0.90,
        huber_delta_cm: float = 0.20,
        huber_delta_diff: float = 0.20,
        n_cold_sobol: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model,
            normalizer,
            device,
            window_hours=window_hours,
            max_iter=int(max_iter),
            gamma=gamma,
            huber_delta_cm=huber_delta_cm,
            huber_delta_diff=huber_delta_diff,
            n_cold_sobol=n_cold_sobol,
            **kwargs,
        )

    def _select_initial_theta(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_win: torch.Tensor,
        P_obs_win: torch.Tensor,
        x_hist_norm_1: torch.Tensor,
        p0_1: torch.Tensor,
        u_fut_norm_1: torch.Tensor,
        p_obs_np: np.ndarray,
        h_eff: int,
        encoded_hist_1: Any,
        theta_anchor: np.ndarray,
        W_p: np.ndarray,
        is_cold_start: bool,
    ) -> Tuple[np.ndarray, float, int, int]:
        if not is_cold_start:
            return (
                np.clip(self.theta_curr, self.theta_lo_np, self.theta_hi_np),
                float("nan"),
                0,
                0,
            )

        theta_phys0 = estimate_physics_warm_start(
            X_hist,
            P_0_ends,
            U_win[:, :h_eff, :],
            P_obs_win[:, :h_eff, :],
            self.pvt_table,
            theta_prior=self.nominal_prior,
            theta_bounds=list(zip(self.theta_lo_np.tolist(), self.theta_hi_np.tolist())),
        )
        # Screen [nominal_anchor, physics_warm_start, + 6 Sobol points] in 1 batched forward pass (bs=8)
        n_sobol = max(2, self.n_cold_sobol)
        grid = _sobol_cold_start_grid(
            n_sobol, self.theta_lo_np, self.theta_hi_np, theta_anchor
        )
        if grid.shape[0] >= 2:
            grid[1] = theta_phys0
        else:
            grid = np.vstack([theta_anchor.reshape(1, 3), theta_phys0.reshape(1, 3)])

        p_batch = self._eval_batch_p_ends(
            grid, x_hist_norm_1, p0_1, u_fut_norm_1, h_eff, encoded_hist_1
        )
        best_idx = 0
        best_cost = float("inf")
        anchor_cost = float("inf")
        for idx in range(grid.shape[0]):
            _, _, d_cost = self._residual_and_weights(p_batch[idx], p_obs_np)
            diff = grid[idx] - theta_anchor
            p_cost = 0.5 * float(diff @ W_p @ diff)
            tot = d_cost + p_cost
            if idx == 0:
                anchor_cost = tot
            if tot < best_cost:
                best_cost = tot
                best_idx = idx
        return grid[best_idx].copy(), anchor_cost, int(grid.shape[0]), 1


# ---------------------------------------------------------------------------
# Registry & Builder
# ---------------------------------------------------------------------------


CALIBRATOR_REGISTRY: Dict[str, Type[BaseOnlineCalibrator]] = {
    "M0": LBFGSBaselineCalibrator,
    "M1": LBFGSUnconstrained48hCalibrator,
    "M2": BatchedLMStaticCalibrator,
    "M3": BatchedLMFisherCalibrator,
    "M4": BatchedLMExtendedWindowCalibrator,
    "M5": BatchedLMHuberCalibrator,
    "M6": UKFSigmaPointCalibrator,
    "M6_huber": HuberUKFSigmaPointCalibrator,
    "M6_iukf": IteratedHuberUKFCalibrator,
    "M7": HybridPhysicsWarmLMCalibrator,
}

DEFAULT_METHOD_IDS: Tuple[str, ...] = (
    "M0",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M6_huber",
    "M6_iukf",
    "M7",
)

_METHOD_ID_LOOKUP: Dict[str, str] = {k.upper(): k for k in CALIBRATOR_REGISTRY}


def normalize_method_id(method_id: str) -> str:
    """Resolve canonical calibrator method ID case-insensitively (e.g. ``m6_huber`` -> ``M6_huber``)."""
    key = str(method_id).strip().upper()
    if key not in _METHOD_ID_LOOKUP:
        raise KeyError(
            f"Unknown calibrator method_id={method_id!r}; expected one of {list(CALIBRATOR_REGISTRY)}"
        )
    return _METHOD_ID_LOOKUP[key]


def build_calibrator(
    method_id: str,
    model: Any,
    normalizer: Any,
    device: torch.device,
    *,
    pvt_table: Optional[TorchPVTTable] = None,
    **kwargs: Any,
) -> BaseOnlineCalibrator:
    """Instantiate one of the benchmarked online calibration methodologies ``M0``--``M7`` (incl. ``M6_huber``, ``M6_iukf``)."""
    key = normalize_method_id(method_id)
    cls = CALIBRATOR_REGISTRY[key]
    return cls(
        model=model,
        normalizer=normalizer,
        device=device,
        pvt_table=pvt_table,
        **kwargs,
    )


__all__ = [
    "BaseOnlineCalibrator",
    "BatchedLMExtendedWindowCalibrator",
    "BatchedLMFisherCalibrator",
    "BatchedLMHuberCalibrator",
    "BatchedLMStaticCalibrator",
    "CALIBRATOR_REGISTRY",
    "CalibrationStepResult",
    "DEFAULT_FD_DELTAS",
    "DEFAULT_METHOD_IDS",
    "DEFAULT_PRIOR_COV_DIAG",
    "HuberUKFSigmaPointCalibrator",
    "HybridPhysicsWarmLMCalibrator",
    "IteratedHuberUKFCalibrator",
    "LBFGSBaselineCalibrator",
    "LBFGSUnconstrained48hCalibrator",
    "PIPELINE_DELTA_Z_M",
    "UKFSigmaPointCalibrator",
    "build_calibrator",
    "clip_symmetric_eigenvalues",
    "compute_cm_and_diff",
    "estimate_physics_warm_start",
    "forward_p_ends_truncated",
    "normalize_method_id",
    "predict_calibrated_horizon",
    "smooth_sigmoid_map_weights",
]

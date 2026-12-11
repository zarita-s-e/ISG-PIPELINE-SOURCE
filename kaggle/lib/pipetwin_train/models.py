"""PipeTwin-450 v4.1 theta-conditioned multi-architecture PyTorch surrogate registry.

Implements:
- `FiLMModulator`: Feature-wise Linear Modulation initialized near identity
- `BasePipelineSurrogate`: Shared causal surrogate contract with strict float32 physical decoding
- `PIGRU`: Fused cuDNN encoder-decoder GRU (zero Python 168-step loops)
- `PILSTM`: Fused cuDNN encoder-decoder LSTM (zero Python 168-step loops)
- `FNOFiLM`: 1-D Spectral Fourier Neural Operator with float32 out-of-place FFT + FiLM
- `PipelineTransformer`: Sinusoidal PE + causal self-attention decoder with theta-token cross-attention
- `MODEL_REGISTRY`, `DEFAULT_HPARAMS`, `normalize_arch_name`, `build_model`, `unwrap_model`,
  `maybe_compile_model`, and `count_parameters`

Designed for full compatibility with `torch.amp.autocast("cuda", dtype=torch.float16)` and
`DistributedDataParallel` (all trainable parameters participate in every forward/backward pass,
and zero in-place autograd mutations occur on saved activations).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_loader import (
    FORECAST_L_F,
    N_INTERIOR_MODES,
    N_SEGMENTS,
    PCHIP_F_SHAPE_40,
    PIPELINE_DIAMETER_M,
    PIPELINE_LENGTH_M,
    PipelineNormalizer,
)
from .physics import DSTIReconstructor, TorchPVTTable


DEFAULT_BAROTROPIC_MASS_SKIP: bool = True
DEFAULT_HIST_FLOW_DROP_PROB: float = 0.45
DEFAULT_HIST_DP_JITTER_STD: float = 0.05
DEFAULT_DRIFT_DEBIAS_BOUNDARY: bool = True


class FiLMModulator(nn.Module):
    """Feature-wise Linear Modulation: (1 + d_gamma(theta)) * h + beta(theta), initialized near identity."""

    def __init__(
        self,
        theta_dim: int,
        feat_dim: int,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        h_dim = int(hidden_dim) if hidden_dim is not None else max(32, int(feat_dim) // 2)
        self.net = nn.Sequential(
            nn.Linear(int(theta_dim), h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, 2 * int(feat_dim)),
        )
        # Small non-zero final init so modulation starts near identity while d/dtheta != 0 at step 0
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        gb = self.net(theta)  # (B, 2 * F)
        d_gamma, beta = gb.chunk(2, dim=-1)
        while d_gamma.ndim < h.ndim:
            d_gamma = d_gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        d_gamma = d_gamma.to(dtype=h.dtype)
        beta = beta.to(dtype=h.dtype)
        return (1.0 + d_gamma) * h + beta


class BasePipelineSurrogate(nn.Module):
    """Unified multi-architecture surrogate contract.

    All subclasses accept:
        X_hist   : (B, 13, 6) normalized SCADA lookback history
        P_0_ends : (B, 2) physical bar endpoint pressures at origin t0
        U_fut    : (B, 168, 4) normalized future scheduled controls
        theta    : (B, 3) normalized physical parameters [alpha_eps, k_c, eps_drift]

    and return a physical-unit float32 dictionary:
        P_ends_fut  : (B, 168, 2) bar
        mode_dP_bar : (B, 168, 1) bar
        mode_psi    : (B, 168, 38) bar
        delta_F_seg : (B, 168, 39) kg/s
        linepack_kg : (B, 168, 1) kg
        P_nodes_fut : (B, 168, 40) bar
    """

    arch_name: str = "base"

    def __init__(
        self,
        normalizer: PipelineNormalizer,
        dsti: DSTIReconstructor,
        pvt_table: Optional[TorchPVTTable] = None,
        *,
        feat_dim: int = 128,
        dropout: float = 0.0,
        forecast_len: int = FORECAST_L_F,
        hist_flow_drop_prob: float = DEFAULT_HIST_FLOW_DROP_PROB,
        hist_dp_jitter_std: float = DEFAULT_HIST_DP_JITTER_STD,
        barotropic_mass_skip: bool = DEFAULT_BAROTROPIC_MASS_SKIP,
        drift_debias_boundary: bool = DEFAULT_DRIFT_DEBIAS_BOUNDARY,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.dsti = dsti
        self.pvt_table = pvt_table
        self.feat_dim = int(feat_dim)
        self.forecast_len = int(forecast_len)
        drop_p = float(hist_flow_drop_prob)
        if not (0.0 <= drop_p <= 1.0):
            raise ValueError(f"hist_flow_drop_prob must be in [0.0, 1.0], got {hist_flow_drop_prob}")
        self.hist_flow_drop_prob = drop_p
        dp_jit_std = float(hist_dp_jitter_std)
        if (not math.isfinite(dp_jit_std)) or dp_jit_std < 0.0:
            raise ValueError(f"hist_dp_jitter_std must be >= 0.0, got {hist_dp_jitter_std}")
        self.hist_dp_jitter_std = dp_jit_std
        self.barotropic_mass_skip = bool(barotropic_mass_skip)
        self.drift_debias_boundary = bool(drift_debias_boundary)

        # Precompute nominal trunkline volume V0 [m^3] and PCHIP mean temperature weight f_mean
        if pvt_table is not None and hasattr(pvt_table, "v_unit"):
            self._v0_nominal = float(sum(pvt_table.v_unit.detach().cpu().tolist()))
        else:
            self._v0_nominal = float(
                math.pi * (PIPELINE_DIAMETER_M ** 2) / 4.0 * PIPELINE_LENGTH_M
            )
        self._f_mean = float(np.mean(PCHIP_F_SHAPE_40))

        # Precomputed lead-time features (1, L_F, 3) avoid per-step GPU allocation
        tau = torch.arange(1, self.forecast_len + 1, dtype=torch.float32)
        frac = tau / float(max(self.forecast_len, 1))
        ang = 2.0 * math.pi * (tau / 24.0)
        self.register_buffer(
            "_lead_base",
            torch.stack([frac, torch.sin(ang), torch.cos(ang)], dim=-1).unsqueeze(0),
            persistent=False,
        )

        self.out_film = FiLMModulator(theta_dim=3, feat_dim=self.feat_dim)
        self.out_norm = nn.LayerNorm(self.feat_dim)
        self.out_drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        head_hidden = max(64, self.feat_dim // 2)
        self.head_p_ends = nn.Sequential(
            nn.Linear(self.feat_dim, head_hidden),
            nn.GELU(),
            nn.Linear(head_hidden, 2),
        )
        # Small residual init so initial P_ends_fut starts close to physical anchor P_0_ends
        nn.init.normal_(self.head_p_ends[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_p_ends[-1].bias)

        self.head_mode_psi = nn.Linear(self.feat_dim, N_INTERIOR_MODES)
        nn.init.normal_(self.head_mode_psi.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_mode_psi.bias)

        self.head_delta_f = nn.Linear(self.feat_dim, N_SEGMENTS)
        nn.init.normal_(self.head_delta_f.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_delta_f.bias)

        self.head_linepack = nn.Linear(self.feat_dim, 1)
        nn.init.normal_(self.head_linepack.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_linepack.bias)

    @staticmethod
    def _lead_features(
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Deterministic horizon & 24h diurnal lead-time encodings `(B, L_F, 3)`."""
        tau = torch.arange(1, seq_len + 1, device=device, dtype=torch.float32)
        frac = tau / float(max(seq_len, 1))
        ang = 2.0 * math.pi * (tau / 24.0)
        feats = torch.stack([frac, torch.sin(ang), torch.cos(ang)], dim=-1)  # (L_F, 3)
        return feats.unsqueeze(0).expand(batch_size, -1, -1).to(dtype=dtype)

    def _get_lead_features(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if seq_len <= self.forecast_len:
            base = self._lead_base[:, :seq_len, :]
            if base.device != device or base.dtype != dtype:
                base = base.to(device=device, dtype=dtype)
            return base.expand(batch_size, -1, -1)
        return self._lead_features(batch_size, seq_len, device, dtype)

    @property
    def can_cache_history_across_theta(self) -> bool:
        """True only when ``X_hist`` encoding is independent of ``theta`` (legacy v2.1 mode)."""
        return not self.drift_debias_boundary

    def _eps_drift_phys(self, theta: torch.Tensor) -> torch.Tensor:
        """Convert normalized ``theta[..., 2]`` into physical ``eps_drift`` [kg/s] in float32."""
        with torch.amp.autocast(device_type=theta.device.type, enabled=False):
            th_mean = self.normalizer.theta_mean[2].to(device=theta.device, dtype=torch.float32)
            th_std = self.normalizer.theta_std[2].to(device=theta.device, dtype=torch.float32)
            return theta[..., 2].float() * th_std + th_mean

    def _debias_x_hist(
        self,
        X_hist: torch.Tensor,
        theta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Fix 1: Subtract physical ``eps_drift`` from normalized ``X_hist[..., 1]`` (``m_in_obs``)."""
        if (not self.drift_debias_boundary) or theta is None:
            return X_hist
        orig_dtype = X_hist.dtype
        with torch.amp.autocast(device_type=X_hist.device.type, enabled=False):
            eps_phys = self._eps_drift_phys(theta)  # (B,)
            sig_x_in = self.normalizer.x_hist_std[1].to(device=X_hist.device, dtype=torch.float32)
            delta_x_in = (eps_phys / sig_x_in).unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
            m_in_corr = (X_hist[..., 1:2].float() - delta_x_in).to(dtype=orig_dtype)
        return torch.cat([X_hist[..., :1], m_in_corr, X_hist[..., 2:]], dim=-1)

    def _debias_u_fut(
        self,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Fix 1: Subtract physical ``eps_drift`` from normalized ``U_fut[..., 0]`` (``m_in_sched_fut``)."""
        if not self.drift_debias_boundary:
            return U_fut
        orig_dtype = U_fut.dtype
        with torch.amp.autocast(device_type=U_fut.device.type, enabled=False):
            eps_phys = self._eps_drift_phys(theta)  # (B,)
            sig_u_in = self.normalizer.u_fut_std[0].to(device=U_fut.device, dtype=torch.float32)
            delta_u_in = (eps_phys / sig_u_in).unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
            m_in_corr = (U_fut[..., 0:1].float() - delta_u_in).to(dtype=orig_dtype)
        return torch.cat([m_in_corr, U_fut[..., 1:]], dim=-1)

    def _mask_theta_for_film(self, theta: torch.Tensor) -> torch.Tensor:
        """Fix 1: Zero out the ``eps_drift`` slot (index 2) so FiLM reads strictly ``(alpha_eps, k_c)``."""
        if not self.drift_debias_boundary:
            return theta
        zero_drift = torch.zeros_like(theta[..., 2:3])
        return torch.cat([theta[..., :2], zero_drift], dim=-1)

    def _apply_hist_flow_dropout(self, X_hist: torch.Tensor) -> torch.Tensor:
        """Fix 2: Training-only per-sample masking of ``X_hist`` flow channels ``(1, 4)`` to ``0.0``."""
        if (not self.training) or self.hist_flow_drop_prob <= 0.0:
            return X_hist
        bsz = int(X_hist.shape[0])
        if bsz == 0:
            return X_hist
        keep = (
            torch.rand((bsz, 1, 1), device=X_hist.device, dtype=torch.float32)
            >= float(self.hist_flow_drop_prob)
        ).to(dtype=X_hist.dtype)
        return torch.cat(
            [
                X_hist[..., 0:1],
                X_hist[..., 1:2] * keep,
                X_hist[..., 2:4],
                X_hist[..., 4:5] * keep,
                X_hist[..., 5:6],
            ],
            dim=-1,
        )

    def _apply_hist_dp_jitter(self, X_hist: torch.Tensor) -> torch.Tensor:
        """Upgrade 2: Training-only differential-pressure jitter on ``X_hist`` channels ``(0, 3)``."""
        if (not self.training) or self.hist_dp_jitter_std <= 0.0:
            return X_hist
        bsz = int(X_hist.shape[0])
        if bsz == 0:
            return X_hist
        orig_dtype = X_hist.dtype
        with torch.amp.autocast(device_type=X_hist.device.type, enabled=False):
            xi = torch.clamp(
                torch.randn((bsz, 1), device=X_hist.device, dtype=torch.float32)
                * float(self.hist_dp_jitter_std),
                -0.25,
                0.25,
            )
            m0 = self.normalizer.x_hist_mean[0].to(device=X_hist.device, dtype=torch.float32)
            s0 = self.normalizer.x_hist_std[0].to(device=X_hist.device, dtype=torch.float32)
            m3 = self.normalizer.x_hist_mean[3].to(device=X_hist.device, dtype=torch.float32)
            s3 = self.normalizer.x_hist_std[3].to(device=X_hist.device, dtype=torch.float32)
            dp = (X_hist[..., 0].float() * s0 + m0) - (X_hist[..., 3].float() * s3 + m3)
            x0_jit = (X_hist[..., 0].float() + (0.5 * xi * dp) / s0).to(dtype=orig_dtype)
            x3_jit = (X_hist[..., 3].float() - (0.5 * xi * dp) / s3).to(dtype=orig_dtype)
        return torch.cat(
            [
                x0_jit.unsqueeze(-1),
                X_hist[..., 1:3],
                x3_jit.unsqueeze(-1),
                X_hist[..., 4:6],
            ],
            dim=-1,
        )

    def _prepare_x_hist(
        self,
        X_hist: torch.Tensor,
        theta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply Fix 1 boundary de-biasing, Fix 2 flow-channel dropout, and Upgrade 2 dP jitter."""
        return self._apply_hist_dp_jitter(
            self._apply_hist_flow_dropout(self._debias_x_hist(X_hist, theta))
        )

    def _compute_barotropic_skip(
        self,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Upgrade 1: Exact float32 cumulative barotropic mass-balance skip ``dP_baro`` [bar] of shape ``(B, W, 1)``."""
        with torch.amp.autocast(device_type=U_fut.device.type, enabled=False):
            u_f = U_fut.float()
            th_f = theta.float()
            p0_f = P_0_ends.float()

            if self.drift_debias_boundary:
                u_corr = self._debias_u_fut(u_f, th_f)
            else:
                eps_phys = self._eps_drift_phys(th_f)
                sig_u_in = self.normalizer.u_fut_std[0].to(device=u_f.device, dtype=torch.float32)
                delta_u_in = (eps_phys / sig_u_in).unsqueeze(-1).unsqueeze(-1)
                u_corr = torch.cat([u_f[..., 0:1] - delta_u_in, u_f[..., 1:]], dim=-1)

            u_mean = self.normalizer.u_fut_mean.to(device=u_f.device, dtype=torch.float32)
            u_std = self.normalizer.u_fut_std.to(device=u_f.device, dtype=torch.float32)

            # Avoid mantissa loss on ~113 kg/s mean flow offsets by subtracting means first
            dm_net = (
                u_corr[..., 0] * u_std[0]
                - u_corr[..., 2] * u_std[2]
                + (u_mean[0] - u_mean[2])
            )  # (B, W) [kg/s]
            dM_cum = torch.cumsum(dm_net * 3600.0, dim=1)  # (B, W) [kg]

            p0_mean_bar = 0.5 * (p0_f[..., 0] + p0_f[..., 1]).unsqueeze(1)  # (B, 1)
            t_in = u_corr[..., 1] * u_std[1] + u_mean[1]
            t_out = u_corr[..., 3] * u_std[3] + u_mean[3]
            t_mean = t_in + float(self._f_mean) * (t_out - t_in)

            if self.pvt_table is not None:
                rho_plus, _ = self.pvt_table.lookup(
                    (p0_mean_bar + 0.25).expand_as(t_mean) * 1.0e5, t_mean
                )
                rho_minus, _ = self.pvt_table.lookup(
                    (p0_mean_bar - 0.25).expand_as(t_mean) * 1.0e5, t_mean
                )
                drho_dp_bar = torch.clamp((rho_plus - rho_minus) / 0.50, min=1.0e-3)
            else:
                drho_dp_bar = torch.full_like(t_mean, 0.78)

            th_mean_1 = self.normalizer.theta_mean[1].to(device=th_f.device, dtype=torch.float32)
            th_std_1 = self.normalizer.theta_std[1].to(device=th_f.device, dtype=torch.float32)
            k_c = torch.clamp(th_f[..., 1] * th_std_1 + th_mean_1, min=0.1)

            v0 = float(self._v0_nominal)
            d_p_baro = dM_cum / (k_c.unsqueeze(1) * v0 * drho_dp_bar)
            return d_p_baro.unsqueeze(-1)

    def decode_p_ends(
        self,
        feat: torch.Tensor,
        P_0_ends: torch.Tensor,
        theta: torch.Tensor,
        *,
        d_p_baro: Optional[torch.Tensor] = None,
        return_delta: bool = False,
    ) -> torch.Tensor:
        """Decode only endpoint pressures ``(B, W, 2)`` (or residuals ``dP_ends``) strictly in float32."""
        th_film = self._mask_theta_for_film(theta)
        h = self.out_drop(self.out_norm(self.out_film(feat, th_film)))
        d_p_ends = self.head_p_ends(h).float()
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            d_p_total = d_p_ends if d_p_baro is None else (d_p_ends + d_p_baro.float())
            if return_delta:
                return d_p_total
            return P_0_ends.float().unsqueeze(1) + d_p_total

    def forward_p_ends(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
        *,
        window_steps: Optional[int] = None,
        encoded_hist: Any = None,
        return_delta: bool = False,
    ) -> torch.Tensor:
        """Fast float32 endpoint-pressure forward supporting causal prefix truncation ``W <= L_F``."""
        seq_in = int(U_fut.shape[1])
        w_eff = seq_in if window_steps is None else max(1, min(int(window_steps), seq_in))
        is_causal = getattr(self, "arch_name", "") in ("pi_gru", "pi_lstm", "transformer")
        u_use = U_fut[:, :w_eff, :] if (is_causal and w_eff < seq_in) else U_fut
        use_cached_hist = (
            encoded_hist is not None
            and hasattr(self, "rollout_from_encoded")
            and self.can_cache_history_across_theta
        )
        if use_cached_hist:
            feat = self.rollout_from_encoded(encoded_hist, P_0_ends, u_use, theta)
        else:
            feat = self.encode_and_rollout(X_hist, P_0_ends, u_use, theta)
        if not is_causal and w_eff < int(feat.shape[1]):
            feat = feat[:, :w_eff, :]
        d_p_baro = (
            self._compute_barotropic_skip(P_0_ends, U_fut[:, :w_eff, :], theta)
            if self.barotropic_mass_skip
            else None
        )
        return self.decode_p_ends(
            feat, P_0_ends, theta, d_p_baro=d_p_baro, return_delta=return_delta
        )

    def _decode_outputs(
        self,
        feat: torch.Tensor,
        P_0_ends: torch.Tensor,
        theta: torch.Tensor,
        *,
        d_p_baro: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode latent horizon features `(B, L_F, F)` into physical-unit float32 outputs."""
        th_film = self._mask_theta_for_film(theta)
        h = self.out_drop(self.out_norm(self.out_film(feat, th_film)))

        d_p_ends = self.head_p_ends(h).float()  # (B, L_F, 2) bar residual
        mode_psi_n = self.head_mode_psi(h).float()
        delta_f_n = self.head_delta_f(h).float()
        lp_n = self.head_linepack(h).float()

        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            d_p_total = d_p_ends if d_p_baro is None else (d_p_ends + d_p_baro.float())
            p_ends_fut = P_0_ends.float().unsqueeze(1) + d_p_total
            mode_dp_bar = p_ends_fut[..., 0:1] - p_ends_fut[..., 1:2]
            mode_psi = self.normalizer.denorm_mode_psi(mode_psi_n)
            delta_f_seg = self.normalizer.denorm_delta_f(delta_f_n)
            linepack_kg = self.normalizer.denorm_linepack(lp_n)
            p_nodes_fut = self.dsti(p_ends_fut, mode_psi)

        return {
            "P_ends_fut": p_ends_fut,
            "mode_dP_bar": mode_dp_bar,
            "mode_psi": mode_psi,
            "delta_F_seg": delta_f_seg,
            "linepack_kg": linepack_kg,
            "P_nodes_fut": p_nodes_fut,
        }

    def encode_and_rollout(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        feat = self.encode_and_rollout(X_hist, P_0_ends, U_fut, theta)
        d_p_baro = (
            self._compute_barotropic_skip(P_0_ends, U_fut, theta)
            if self.barotropic_mass_skip
            else None
        )
        return self._decode_outputs(feat, P_0_ends, theta, d_p_baro=d_p_baro)


class PIGRU(BasePipelineSurrogate):
    """Primary Architecture: Fused cuDNN FiLM-Conditioned Encoder-Decoder GRU (zero Python time loop)."""

    arch_name: str = "pi_gru"

    def __init__(
        self,
        normalizer: PipelineNormalizer,
        dsti: DSTIReconstructor,
        pvt_table: Optional[TorchPVTTable] = None,
        *,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.05,
        hist_flow_drop_prob: float = DEFAULT_HIST_FLOW_DROP_PROB,
        hist_dp_jitter_std: float = DEFAULT_HIST_DP_JITTER_STD,
        barotropic_mass_skip: bool = DEFAULT_BAROTROPIC_MASS_SKIP,
        drift_debias_boundary: bool = DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        **_unused: Any,
    ) -> None:
        super().__init__(
            normalizer,
            dsti,
            pvt_table,
            feat_dim=int(hidden_dim),
            dropout=float(dropout),
            hist_flow_drop_prob=float(hist_flow_drop_prob),
            hist_dp_jitter_std=float(hist_dp_jitter_std),
            barotropic_mass_skip=bool(barotropic_mass_skip),
            drift_debias_boundary=bool(drift_debias_boundary),
        )
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        rnn_drop = float(dropout) if self.num_layers > 1 else 0.0

        self.encoder = nn.GRU(
            input_size=6,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_drop,
        )
        self.h0_films = nn.ModuleList(
            [FiLMModulator(theta_dim=3, feat_dim=self.hidden_dim) for _ in range(self.num_layers)]
        )
        # Decoder inputs: [U_fut(4), norm(P_0_ends)(2), lead(3), theta(3)] = 12
        self.dec_in_proj = nn.Linear(12, self.hidden_dim)
        self.dec_in_film = FiLMModulator(theta_dim=3, feat_dim=self.hidden_dim)
        self.decoder = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_drop,
        )

    def encode_history(
        self,
        X_hist: torch.Tensor,
        theta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode lookback history (de-biased by ``theta[..., 2]`` when Fix 1 is active) into ``(num_layers, B, H)``."""
        x_in = self._prepare_x_hist(X_hist, theta)
        _, h_enc = self.encoder(x_in)
        return h_enc

    def rollout_from_encoded(
        self,
        h_enc: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Run FiLM-conditioned decoder over ``U_fut`` (any prefix ``W <= L_F``) from encoded ``h_enc``."""
        B, L_F, _ = U_fut.shape
        u_corr = self._debias_u_fut(U_fut, theta)
        th_film = self._mask_theta_for_film(theta)
        h_enc_b = h_enc.expand(-1, B, -1) if (h_enc.shape[1] == 1 and B > 1) else h_enc
        h0 = torch.stack(
            [self.h0_films[layer](h_enc_b[layer], th_film) for layer in range(self.num_layers)],
            dim=0,
        )

        p0_n = self.normalizer.norm_p0_ends(P_0_ends).to(dtype=u_corr.dtype)
        lead = self._get_lead_features(B, L_F, u_corr.device, u_corr.dtype)
        th_seq = th_film.to(dtype=u_corr.dtype).unsqueeze(1).expand(-1, L_F, -1)
        dec_raw = torch.cat(
            [u_corr, p0_n.unsqueeze(1).expand(-1, L_F, -1), lead, th_seq],
            dim=-1,
        )
        dec_in = self.dec_in_film(F.gelu(self.dec_in_proj(dec_raw)), th_film)
        # Single fused cuDNN GRU call over all L_F forecast steps
        dec_out, _ = self.decoder(dec_in, h0.to(dtype=dec_in.dtype).contiguous())
        return dec_out

    def encode_and_rollout(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        h_enc = self.encode_history(X_hist, theta)
        return self.rollout_from_encoded(h_enc, P_0_ends, U_fut, theta)


class PILSTM(BasePipelineSurrogate):
    """Recurrent Baseline: Fused cuDNN FiLM-Conditioned Encoder-Decoder LSTM (zero Python time loop)."""

    arch_name: str = "pi_lstm"

    def __init__(
        self,
        normalizer: PipelineNormalizer,
        dsti: DSTIReconstructor,
        pvt_table: Optional[TorchPVTTable] = None,
        *,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.05,
        hist_flow_drop_prob: float = DEFAULT_HIST_FLOW_DROP_PROB,
        hist_dp_jitter_std: float = DEFAULT_HIST_DP_JITTER_STD,
        barotropic_mass_skip: bool = DEFAULT_BAROTROPIC_MASS_SKIP,
        drift_debias_boundary: bool = DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        **_unused: Any,
    ) -> None:
        super().__init__(
            normalizer,
            dsti,
            pvt_table,
            feat_dim=int(hidden_dim),
            dropout=float(dropout),
            hist_flow_drop_prob=float(hist_flow_drop_prob),
            hist_dp_jitter_std=float(hist_dp_jitter_std),
            barotropic_mass_skip=bool(barotropic_mass_skip),
            drift_debias_boundary=bool(drift_debias_boundary),
        )
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        rnn_drop = float(dropout) if self.num_layers > 1 else 0.0

        self.encoder = nn.LSTM(
            input_size=6,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_drop,
        )
        self.h0_films = nn.ModuleList(
            [FiLMModulator(theta_dim=3, feat_dim=self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.c0_films = nn.ModuleList(
            [FiLMModulator(theta_dim=3, feat_dim=self.hidden_dim) for _ in range(self.num_layers)]
        )
        self.dec_in_proj = nn.Linear(12, self.hidden_dim)
        self.dec_in_film = FiLMModulator(theta_dim=3, feat_dim=self.hidden_dim)
        self.decoder = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_drop,
        )

    def encode_history(
        self,
        X_hist: torch.Tensor,
        theta: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode lookback history (de-biased by ``theta[..., 2]`` when Fix 1 is active) into ``(h_enc, c_enc)``."""
        x_in = self._prepare_x_hist(X_hist, theta)
        _, (h_enc, c_enc) = self.encoder(x_in)
        return (h_enc, c_enc)

    def rollout_from_encoded(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Run FiLM-conditioned LSTM decoder over ``U_fut`` (any prefix ``W <= L_F``) from encoded state."""
        B, L_F, _ = U_fut.shape
        u_corr = self._debias_u_fut(U_fut, theta)
        th_film = self._mask_theta_for_film(theta)
        h_enc, c_enc = encoded
        h_enc_b = h_enc.expand(-1, B, -1) if (h_enc.shape[1] == 1 and B > 1) else h_enc
        c_enc_b = c_enc.expand(-1, B, -1) if (c_enc.shape[1] == 1 and B > 1) else c_enc
        h0 = torch.stack(
            [self.h0_films[layer](h_enc_b[layer], th_film) for layer in range(self.num_layers)],
            dim=0,
        )
        c0 = torch.stack(
            [self.c0_films[layer](c_enc_b[layer], th_film) for layer in range(self.num_layers)],
            dim=0,
        )

        p0_n = self.normalizer.norm_p0_ends(P_0_ends).to(dtype=u_corr.dtype)
        lead = self._get_lead_features(B, L_F, u_corr.device, u_corr.dtype)
        th_seq = th_film.to(dtype=u_corr.dtype).unsqueeze(1).expand(-1, L_F, -1)
        dec_raw = torch.cat(
            [u_corr, p0_n.unsqueeze(1).expand(-1, L_F, -1), lead, th_seq],
            dim=-1,
        )
        dec_in = self.dec_in_film(F.gelu(self.dec_in_proj(dec_raw)), th_film)
        # Single fused cuDNN LSTM call over all L_F forecast steps
        dec_out, _ = self.decoder(
            dec_in,
            (h0.to(dtype=dec_in.dtype).contiguous(), c0.to(dtype=dec_in.dtype).contiguous()),
        )
        return dec_out

    def encode_and_rollout(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encode_history(X_hist, theta)
        return self.rollout_from_encoded(encoded, P_0_ends, U_fut, theta)


class _SpectralConv1d(nn.Module):
    """1-D Temporal Fourier layer executing FFT strictly in float32 with out-of-place padding."""

    def __init__(self, in_channels: int, out_channels: int, modes: int = 24) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / math.sqrt(float(self.in_channels * self.out_channels))
        self.weights_real = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes)
        )
        self.weights_imag = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L_F)
        orig_dtype = x.dtype
        seq_len = x.shape[-1]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x.float()
            x_ft = torch.fft.rfft(x_f32, dim=-1)
            n_freq = x_ft.shape[-1]
            k_eff = min(self.modes, n_freq)
            w = torch.complex(
                self.weights_real[:, :, :k_eff].float(),
                self.weights_imag[:, :, :k_eff].float(),
            )
            y_ft = torch.einsum("bix,iox->box", x_ft[:, :, :k_eff], w)
            if k_eff < n_freq:
                pad_zeros = torch.zeros(
                    x_f32.shape[0],
                    self.out_channels,
                    n_freq - k_eff,
                    dtype=torch.cfloat,
                    device=x.device,
                )
                out_ft = torch.cat([y_ft, pad_zeros], dim=-1)
            else:
                out_ft = y_ft
            out = torch.fft.irfft(out_ft, n=seq_len, dim=-1)
        return out.to(dtype=orig_dtype)


class FNOFiLM(BasePipelineSurrogate):
    """1-D Temporal Fourier Neural Operator with per-block FiLM(theta) conditioning."""

    arch_name: str = "fno_film"

    def __init__(
        self,
        normalizer: PipelineNormalizer,
        dsti: DSTIReconstructor,
        pvt_table: Optional[TorchPVTTable] = None,
        *,
        width: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        num_layers: int = 4,
        fourier_modes: int = 24,
        dropout: float = 0.05,
        hist_flow_drop_prob: float = DEFAULT_HIST_FLOW_DROP_PROB,
        hist_dp_jitter_std: float = DEFAULT_HIST_DP_JITTER_STD,
        barotropic_mass_skip: bool = DEFAULT_BAROTROPIC_MASS_SKIP,
        drift_debias_boundary: bool = DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        **_unused: Any,
    ) -> None:
        c_width = int(width if width is not None else (hidden_dim if hidden_dim is not None else 128))
        super().__init__(
            normalizer,
            dsti,
            pvt_table,
            feat_dim=c_width,
            dropout=float(dropout),
            hist_flow_drop_prob=float(hist_flow_drop_prob),
            hist_dp_jitter_std=float(hist_dp_jitter_std),
            barotropic_mass_skip=bool(barotropic_mass_skip),
            drift_debias_boundary=bool(drift_debias_boundary),
        )
        self.width = c_width
        self.num_layers = int(num_layers)
        self.fourier_modes = int(fourier_modes)

        # Lightweight 1-D convolutional history encoder over X_hist (B, 6, 13) -> summary (B, width)
        self.hist_conv = nn.Sequential(
            nn.Conv1d(6, self.width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.width, self.width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.hist_proj = nn.Linear(2 * self.width, self.width)
        self.lift = nn.Linear(12 + self.width, self.width)

        self.spec_convs = nn.ModuleList(
            [_SpectralConv1d(self.width, self.width, modes=self.fourier_modes) for _ in range(self.num_layers)]
        )
        self.pointwise = nn.ModuleList(
            [nn.Conv1d(self.width, self.width, kernel_size=1) for _ in range(self.num_layers)]
        )
        self.block_films = nn.ModuleList(
            [FiLMModulator(theta_dim=3, feat_dim=self.width) for _ in range(self.num_layers)]
        )
        self.block_norms = nn.ModuleList(
            [nn.LayerNorm(self.width) for _ in range(self.num_layers)]
        )
        self.block_drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

    def encode_and_rollout(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        B, L_F, _ = U_fut.shape
        x_in = self._prepare_x_hist(X_hist, theta)
        u_corr = self._debias_u_fut(U_fut, theta)
        th_film = self._mask_theta_for_film(theta)

        h_seq = self.hist_conv(x_in.transpose(1, 2))  # (B, C, L_H)
        h_summary = self.hist_proj(torch.cat([h_seq[:, :, -1], h_seq.mean(dim=-1)], dim=-1))  # (B, C)

        p0_n = self.normalizer.norm_p0_ends(P_0_ends).to(dtype=u_corr.dtype)
        lead = self._get_lead_features(B, L_F, u_corr.device, u_corr.dtype)
        th_seq = th_film.to(dtype=u_corr.dtype).unsqueeze(1).expand(-1, L_F, -1)
        lift_in = torch.cat(
            [
                u_corr,
                p0_n.unsqueeze(1).expand(-1, L_F, -1),
                lead,
                th_seq,
                h_summary.to(dtype=u_corr.dtype).unsqueeze(1).expand(-1, L_F, -1),
            ],
            dim=-1,
        )
        x = self.lift(lift_in)  # (B, L_F, C)

        for spec, pw, film, norm in zip(
            self.spec_convs, self.pointwise, self.block_films, self.block_norms
        ):
            xc = x.transpose(1, 2)  # (B, C, L_F)
            y = (spec(xc) + pw(xc)).transpose(1, 2)  # (B, L_F, C)
            y = film(norm(y), th_film)
            x = x + self.block_drop(F.gelu(y))
        return x


class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / float(d_model))
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :].to(device=x.device, dtype=x.dtype)


class PipelineTransformer(BasePipelineSurrogate):
    """Causal Horizon Transformer with theta-token cross-attention and FiLM conditioning."""

    arch_name: str = "transformer"

    def __init__(
        self,
        normalizer: PipelineNormalizer,
        dsti: DSTIReconstructor,
        pvt_table: Optional[TorchPVTTable] = None,
        *,
        d_model: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        num_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.10,
        hist_flow_drop_prob: float = DEFAULT_HIST_FLOW_DROP_PROB,
        hist_dp_jitter_std: float = DEFAULT_HIST_DP_JITTER_STD,
        barotropic_mass_skip: bool = DEFAULT_BAROTROPIC_MASS_SKIP,
        drift_debias_boundary: bool = DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        **_unused: Any,
    ) -> None:
        dm = int(d_model if d_model is not None else (hidden_dim if hidden_dim is not None else 192))
        nh = int(n_heads)
        if dm % nh != 0:
            nh = 4 if dm % 4 == 0 else 1
        super().__init__(
            normalizer,
            dsti,
            pvt_table,
            feat_dim=dm,
            dropout=float(dropout),
            hist_flow_drop_prob=float(hist_flow_drop_prob),
            hist_dp_jitter_std=float(hist_dp_jitter_std),
            barotropic_mass_skip=bool(barotropic_mass_skip),
            drift_debias_boundary=bool(drift_debias_boundary),
        )
        self.d_model = dm
        self.num_layers = int(num_layers)
        self.n_heads = nh
        ff_dim = 4 * self.d_model

        self.hist_in = nn.Linear(6, self.d_model)
        self.theta_tok = nn.Linear(3, self.d_model)
        self.fut_in = nn.Linear(12, self.d_model)
        self.fut_film = FiLMModulator(theta_dim=3, feat_dim=self.d_model)

        self.pos_enc_hist = _SinusoidalPositionalEncoding(self.d_model, max_len=64)
        self.pos_enc_fut = _SinusoidalPositionalEncoding(self.d_model, max_len=256)
        self.register_buffer(
            "_causal_mask",
            torch.triu(torch.ones((self.forecast_len, self.forecast_len), dtype=torch.bool), diagonal=1),
            persistent=False,
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=ff_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=max(1, self.num_layers // 2),
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=ff_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=self.num_layers)

    def encode_and_rollout(
        self,
        X_hist: torch.Tensor,
        P_0_ends: torch.Tensor,
        U_fut: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        B, L_F, _ = U_fut.shape
        x_in = self._prepare_x_hist(X_hist, theta)
        u_corr = self._debias_u_fut(U_fut, theta)
        th_film = self._mask_theta_for_film(theta)

        hist_toks = self.pos_enc_hist(self.hist_in(x_in))  # (B, 13, D)
        th_token = self.theta_tok(th_film.to(dtype=x_in.dtype)).unsqueeze(1).to(dtype=hist_toks.dtype)
        mem = self.encoder(torch.cat([th_token, hist_toks], dim=1))  # (B, 14, D)

        p0_n = self.normalizer.norm_p0_ends(P_0_ends).to(dtype=u_corr.dtype)
        lead = self._get_lead_features(B, L_F, u_corr.device, u_corr.dtype)
        th_seq = th_film.to(dtype=u_corr.dtype).unsqueeze(1).expand(-1, L_F, -1)
        fut_raw = torch.cat(
            [u_corr, p0_n.unsqueeze(1).expand(-1, L_F, -1), lead, th_seq],
            dim=-1,
        )
        tgt = self.pos_enc_fut(self.fut_film(self.fut_in(fut_raw), th_film))

        if L_F <= self.forecast_len and self._causal_mask.device == u_corr.device:
            causal_mask = self._causal_mask[:L_F, :L_F]
        else:
            causal_mask = torch.triu(
                torch.ones((L_F, L_F), device=u_corr.device, dtype=torch.bool),
                diagonal=1,
            )
        return self.decoder(tgt, mem, tgt_mask=causal_mask)


MODEL_REGISTRY: Dict[str, Type[BasePipelineSurrogate]] = {
    "pi_gru": PIGRU,
    "pi_lstm": PILSTM,
    "fno_film": FNOFiLM,
    "transformer": PipelineTransformer,
}

# Default per-GPU batch size = 256 (512 effective across Kaggle 2x Tesla T4 DDP)
DEFAULT_BATCH_SIZE: int = 256

DEFAULT_HPARAMS: Dict[str, Dict[str, Any]] = {
    "pi_gru": {
        "hidden_dim": 256,
        "num_layers": 2,
        "dropout": 0.05,
        "hist_flow_drop_prob": DEFAULT_HIST_FLOW_DROP_PROB,
        "hist_dp_jitter_std": DEFAULT_HIST_DP_JITTER_STD,
        "barotropic_mass_skip": DEFAULT_BAROTROPIC_MASS_SKIP,
        "drift_debias_boundary": DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-4,
        "batch_size": DEFAULT_BATCH_SIZE,
        "w2": 0.25,
        "w3": 0.50,
        "w4": 1.00,
        "w5": 0.10,
    },
    "pi_lstm": {
        "hidden_dim": 256,
        "num_layers": 2,
        "dropout": 0.05,
        "hist_flow_drop_prob": DEFAULT_HIST_FLOW_DROP_PROB,
        "hist_dp_jitter_std": DEFAULT_HIST_DP_JITTER_STD,
        "barotropic_mass_skip": DEFAULT_BAROTROPIC_MASS_SKIP,
        "drift_debias_boundary": DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-4,
        "batch_size": DEFAULT_BATCH_SIZE,
        "w2": 0.25,
        "w3": 0.50,
        "w4": 1.00,
        "w5": 0.10,
    },
    "fno_film": {
        "width": 128,
        "num_layers": 4,
        "fourier_modes": 24,
        "dropout": 0.05,
        "hist_flow_drop_prob": DEFAULT_HIST_FLOW_DROP_PROB,
        "hist_dp_jitter_std": DEFAULT_HIST_DP_JITTER_STD,
        "barotropic_mass_skip": DEFAULT_BAROTROPIC_MASS_SKIP,
        "drift_debias_boundary": DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        "learning_rate": 1.5e-3,
        "weight_decay": 1.0e-4,
        "batch_size": DEFAULT_BATCH_SIZE,
        "w2": 0.25,
        "w3": 0.50,
        "w4": 1.00,
        "w5": 0.10,
    },
    "transformer": {
        "d_model": 192,
        "num_layers": 3,
        "n_heads": 4,
        "dropout": 0.10,
        "hist_flow_drop_prob": DEFAULT_HIST_FLOW_DROP_PROB,
        "hist_dp_jitter_std": DEFAULT_HIST_DP_JITTER_STD,
        "barotropic_mass_skip": DEFAULT_BAROTROPIC_MASS_SKIP,
        "drift_debias_boundary": DEFAULT_DRIFT_DEBIAS_BOUNDARY,
        "learning_rate": 5.0e-4,
        "weight_decay": 1.0e-4,
        "batch_size": DEFAULT_BATCH_SIZE,
        "w2": 0.25,
        "w3": 0.50,
        "w4": 1.00,
        "w5": 0.10,
    },
}


def normalize_arch_name(arch: str) -> str:
    """Normalize architecture identifiers (e.g. 'pi-gru' -> 'pi_gru', 'FNO-FiLM' -> 'fno_film')."""
    key = str(arch).strip().lower().replace("-", "_")
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown architecture {arch!r}. Supported: {sorted(MODEL_REGISTRY.keys())}"
        )
    return key


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying nn.Module unwrapped from DDP/DataParallel (.module) and torch.compile (._orig_mod)."""
    cur = model
    while True:
        if isinstance(cur, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            cur = cur.module
        elif hasattr(cur, "_orig_mod") and isinstance(getattr(cur, "_orig_mod"), nn.Module):
            cur = cur._orig_mod
        else:
            return cur


def maybe_compile_model(
    model: nn.Module,
    *,
    enabled: bool = False,
    mode: str = "reduce-overhead",
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Optionally wrap a CUDA model with `torch.compile(model, mode='reduce-overhead')`."""
    if not enabled:
        return model
    dev = device
    if dev is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    if dev.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        compiled = torch.compile(model, mode=str(mode))
        print(f"[torch.compile] Wrapped {unwrap_model(model).__class__.__name__} with mode={mode!r}")
        return compiled
    except Exception as exc:
        print(f"[torch.compile WARN] Falling back to eager execution ({exc})")
        return model


def build_model(
    arch: str,
    hparams: Optional[Dict[str, Any]],
    normalizer: PipelineNormalizer,
    dsti: DSTIReconstructor,
    pvt_table: Optional[TorchPVTTable] = None,
) -> BasePipelineSurrogate:
    """Instantiate a surrogate architecture from MODEL_REGISTRY merged with DEFAULT_HPARAMS."""
    key = normalize_arch_name(arch)
    merged = dict(DEFAULT_HPARAMS[key])
    if hparams:
        merged.update(hparams)
    cls = MODEL_REGISTRY[key]
    return cls(normalizer=normalizer, dsti=dsti, pvt_table=pvt_table, **merged)


def count_parameters(model: nn.Module) -> int:
    """Return total count of trainable parameters."""
    raw = unwrap_model(model)
    return int(sum(p.numel() for p in raw.parameters() if p.requires_grad))


__all__ = [
    "FiLMModulator",
    "BasePipelineSurrogate",
    "PIGRU",
    "PILSTM",
    "FNOFiLM",
    "PipelineTransformer",
    "MODEL_REGISTRY",
    "DEFAULT_BAROTROPIC_MASS_SKIP",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_DRIFT_DEBIAS_BOUNDARY",
    "DEFAULT_HIST_DP_JITTER_STD",
    "DEFAULT_HIST_FLOW_DROP_PROB",
    "DEFAULT_HPARAMS",
    "normalize_arch_name",
    "unwrap_model",
    "maybe_compile_model",
    "build_model",
    "count_parameters",
]

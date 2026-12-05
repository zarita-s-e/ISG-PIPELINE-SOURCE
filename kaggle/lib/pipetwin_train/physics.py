"""PipeTwin-450 v4.1 differentiable GERG-2008 PVT, DST-I modal reconstruction, and 5-term physics loss.

All thermodynamic lookups, DST-I reconstructions, continuity residuals, and second-order
steady-state decoupling penalties execute strictly in float32 (AMP disabled) so CUDA FP16
mixed-precision training never suffers precision collapse or linepack overflow.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import math
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_loader import (
    N_NODES,
    PCHIP_F_SHAPE_40,
    PIPELINE_DIAMETER_M,
    PIPELINE_LENGTH_M,
    PipelineNormalizer,
    make_dataloader,
)


def _unwrap_for_grad_penalty(model: nn.Module) -> nn.Module:
    """Unwrap DistributedDataParallel/DataParallel (.module) and torch.compile (._orig_mod)."""
    cur = model
    while True:
        if isinstance(cur, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            cur = cur.module
        elif hasattr(cur, "_orig_mod") and isinstance(getattr(cur, "_orig_mod"), nn.Module):
            cur = cur._orig_mod
        else:
            return cur


@contextmanager
def _double_backward_safe_context(device: torch.device) -> Iterator[None]:
    """Disable AMP, cuDNN RNN kernels, and Flash/MemEff SDPA so double-backward (`create_graph=True`) is safe on CPU & CUDA."""
    with ExitStack() as stack:
        stack.enter_context(torch.amp.autocast(device_type=device.type, enabled=False))
        stack.enter_context(torch.backends.cudnn.flags(enabled=False))
        if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
            stack.enter_context(
                torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            )
        elif device.type == "cuda" and hasattr(torch.backends.cuda, "sdp_kernel"):
            stack.enter_context(
                torch.backends.cuda.sdp_kernel(
                    enable_flash=False,
                    enable_mem_efficient=False,
                    enable_math=True,
                )
            )
        yield


double_backward_safe_context = _double_backward_safe_context


class TorchPVTTable(nn.Module):
    """Frozen differentiable float32 bilinear GERG-2008 PVT lookup & half-cell EOS linepack module.

    Loads `gerg2008_pvt_50x50_<sha8>.npz` (P_grid in Pa [1e5..1e7], T_grid in K [230..350],
    rho_grid in kg/m^3, drho_dp_grid in kg/(m^3*Pa)) and embeds PipeTwin-450 geometry & PCHIP f_shape.
    Safely promotes AMP float16 inputs to float32 internally.
    """

    def __init__(
        self,
        npz_path: Union[str, Path],
        *,
        length_m: float = PIPELINE_LENGTH_M,
        diameter_m: float = PIPELINE_DIAMETER_M,
        n_nodes: int = N_NODES,
        f_shape: Sequence[float] = PCHIP_F_SHAPE_40,
    ) -> None:
        super().__init__()
        path = Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(f"GERG-2008 PVT lookup table not found: {path}")

        with np.load(path, allow_pickle=True) as npz:
            p_grid = np.asarray(npz["P_grid"], dtype=np.float64)
            t_grid = np.asarray(npz["T_grid"], dtype=np.float64)
            rho_grid = np.asarray(npz["rho_grid"], dtype=np.float64)
            drho_dp_grid = np.asarray(npz["drho_dp_grid"], dtype=np.float64)

        self.npz_path = str(path)
        self.P_min = float(p_grid[0])
        self.dP = float(p_grid[1] - p_grid[0])
        self.nP = int(p_grid.size)
        self.P_max = self.P_min + (self.nP - 1) * self.dP

        self.T_min = float(t_grid[0])
        self.dT = float(t_grid[1] - t_grid[0])
        self.nT = int(t_grid.size)
        self.T_max = self.T_min + (self.nT - 1) * self.dT

        self.n_nodes = int(n_nodes)
        self.length_m = float(length_m)
        self.diameter_m = float(diameter_m)
        self.area_m2 = math.pi * (self.diameter_m ** 2) / 4.0
        self.dx_m = self.length_m / float(self.n_nodes - 1)

        weights = np.ones(self.n_nodes, dtype=np.float64)
        weights[0] = 0.5
        weights[-1] = 0.5
        v_unit = weights * (self.area_m2 * self.dx_m)

        self.register_buffer("rho_grid", torch.tensor(rho_grid, dtype=torch.float32))
        self.register_buffer("drho_dp_grid", torch.tensor(drho_dp_grid, dtype=torch.float32))
        self.register_buffer("f_shape", torch.tensor(list(f_shape), dtype=torch.float32))
        self.register_buffer("v_unit", torch.tensor(v_unit, dtype=torch.float32))

    def _interp2d(
        self,
        P_Pa: torch.Tensor,
        T_K: torch.Tensor,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=P_Pa.device.type, enabled=False):
            p_c = torch.clamp(P_Pa.float(), min=self.P_min, max=self.P_max)
            t_c = torch.clamp(T_K.float().to(device=p_c.device), min=self.T_min, max=self.T_max)
            g = grid.to(device=p_c.device, dtype=torch.float32)

            p_float = (p_c - self.P_min) / self.dP
            t_float = (t_c - self.T_min) / self.dT

            p_idx = torch.clamp(torch.floor(p_float).to(torch.long), 0, self.nP - 2)
            t_idx = torch.clamp(torch.floor(t_float).to(torch.long), 0, self.nT - 2)

            u = p_float - p_idx.to(torch.float32)
            v = t_float - t_idx.to(torch.float32)

            v00 = g[p_idx, t_idx]
            v10 = g[p_idx + 1, t_idx]
            v01 = g[p_idx, t_idx + 1]
            v11 = g[p_idx + 1, t_idx + 1]

            return (
                (1.0 - u) * (1.0 - v) * v00
                + u * (1.0 - v) * v10
                + (1.0 - u) * v * v01
                + u * v * v11
            )

    def lookup(self, P_Pa: torch.Tensor, T_K: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(rho [kg/m^3], drho_dp [kg/(m^3*Pa)])` strictly in float32."""
        with torch.amp.autocast(device_type=P_Pa.device.type, enabled=False):
            rho = self._interp2d(P_Pa, T_K, self.rho_grid)
            drho_dp = self._interp2d(P_Pa, T_K, self.drho_dp_grid)
            return rho, drho_dp

    def compute_nodal_temperature(
        self,
        T_in_K: torch.Tensor,
        T_out_K: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 40-node PCHIP temperature field T_i = T_in + f_shape[i] * (T_out - T_in) [K]."""
        with torch.amp.autocast(device_type=T_in_K.device.type, enabled=False):
            t_in = T_in_K.float()
            t_out = T_out_K.float().to(device=t_in.device)
            if t_in.ndim == 0 or t_in.shape[-1] != 1:
                t_in = t_in.unsqueeze(-1)
                t_out = t_out.unsqueeze(-1)
            f = self.f_shape.to(device=t_in.device, dtype=torch.float32)
            return t_in + f * (t_out - t_in)

    def half_cell_volumes(self, k_c: Union[float, torch.Tensor]) -> torch.Tensor:
        """Compute half-cell nodal volumes V_i(k_c) = k_c * w_i * A * dx [m^3] strictly in float32."""
        v_u = self.v_unit
        if not torch.is_tensor(k_c):
            return float(k_c) * v_u.float()
        with torch.amp.autocast(device_type=k_c.device.type, enabled=False):
            kc_f = k_c.float()
            if kc_f.ndim == 0 or kc_f.shape[-1] != 1:
                kc_f = kc_f.unsqueeze(-1)
            return kc_f * v_u.to(device=kc_f.device, dtype=torch.float32)

    def compute_linepack_eos(
        self,
        P_nodes_bar: torch.Tensor,
        T_in_K: torch.Tensor,
        T_out_K: torch.Tensor,
        k_c: Union[float, torch.Tensor],
        *,
        t_nodes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute half-cell GERG-2008 EOS linepack M_EOS = sum_i V_i(k_c) * rho(P_i, T_i) [kg]."""
        with torch.amp.autocast(device_type=P_nodes_bar.device.type, enabled=False):
            p_pa = P_nodes_bar.float() * 1.0e5
            t_field = (
                t_nodes.float().to(device=p_pa.device)
                if t_nodes is not None
                else self.compute_nodal_temperature(T_in_K, T_out_K).to(device=p_pa.device)
            )
            rho_nodes, _ = self.lookup(p_pa, t_field)
            v_u = self.v_unit.to(device=p_pa.device, dtype=torch.float32)
            base_mass = torch.sum(rho_nodes * v_u, dim=-1)
            if not torch.is_tensor(k_c):
                return float(k_c) * base_mass
            kc_t = k_c.float().to(device=p_pa.device)
            while kc_t.ndim < base_mass.ndim:
                kc_t = kc_t.unsqueeze(-1)
            return kc_t * base_mass


@torch.no_grad()
def verify_pvt_parity(
    projection_dir: Union[str, Path],
    pvt_table: TorchPVTTable,
    modal_basis_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    tol: float = 1.0e-4,
    max_checked: int = 128,
    split: str = "train",
    *,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Assert float32 TorchPVTTable `m0_eos` & `linepack_kg[0]` relative parity < tol on steady-prefix windows.

    Filters strictly steady-prefix windows `(a_tau <= 1e-12) & (t0_s < 172800)` where `t0 + 1h <= 48h`
    so `T_quad(t0+1h) == T_inst(t0)` and `P_nodes(t0+1h) == P_nodes(t0)` with zero SCADA noise.
    """
    proj = Path(projection_dir)
    mb_path = Path(modal_basis_path) if modal_basis_path is not None else (proj / "modal_basis.npz")
    eff_device = device if device is not None else pvt_table.rho_grid.device

    with np.load(mb_path, allow_pickle=False) as mb:
        psi_np = np.asarray(mb["psi"], dtype=np.float64)
    psi_t = torch.tensor(psi_np, dtype=torch.float32, device=eff_device)
    s_t = torch.linspace(0.0, 1.0, N_NODES, dtype=torch.float32, device=eff_device)

    loader = make_dataloader(
        proj,
        split=str(split),
        batch_size=256,
        shuffle=False,
        num_workers=0,
        preload_ram=False,
    )

    max_err_m0 = 0.0
    max_err_lp0 = 0.0
    n_checked = 0

    for batch in loader:
        a_tau = batch["a_tau"]
        t0_s = batch["t0_s"]
        mask = (a_tau <= 1.0e-12) & (t0_s < 172_800)
        if not bool(torch.any(mask)):
            continue

        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if n_checked + idx.numel() > max_checked:
            idx = idx[: max(1, max_checked - n_checked)]

        p_ends_0 = batch["P_ends_fut"][idx, 0, :].to(device=eff_device, dtype=torch.float32)
        c_0 = batch["mode_psi"][idx, 0, :].to(device=eff_device, dtype=torch.float32)
        u_0 = batch["U_fut"][idx, 0, :].to(device=eff_device, dtype=torch.float32)
        k_c = batch["theta"][idx, 1].to(device=eff_device, dtype=torch.float32)
        m0_ref = batch["m0_eos"][idx, 0].to(device=eff_device, dtype=torch.float32)
        lp0_ref = batch["linepack_kg"][idx, 0, 0].to(device=eff_device, dtype=torch.float32)

        chord = (1.0 - s_t) * p_ends_0[:, 0:1] + s_t * p_ends_0[:, 1:2]
        interior = chord[:, 1:-1] + torch.matmul(c_0, psi_t)
        p_nodes = torch.cat([p_ends_0[:, 0:1], interior, p_ends_0[:, 1:2]], dim=-1)

        m_hat = pvt_table.compute_linepack_eos(p_nodes, u_0[:, 1], u_0[:, 3], k_c)
        err_m0 = float(torch.max(torch.abs(m_hat - m0_ref) / torch.clamp(m0_ref.abs(), min=1.0)).item())
        err_lp0 = float(torch.max(torch.abs(m_hat - lp0_ref) / torch.clamp(lp0_ref.abs(), min=1.0)).item())
        max_err_m0 = max(max_err_m0, err_m0)
        max_err_lp0 = max(max_err_lp0, err_lp0)
        n_checked += int(idx.numel())
        if n_checked >= max_checked:
            break

    if n_checked == 0:
        raise RuntimeError(
            "No steady-prefix train windows (`a_tau <= 1e-12 & t0_s < 172800`) found for PVT parity gate!"
        )
    if max_err_m0 >= tol or max_err_lp0 >= tol:
        raise AssertionError(
            f"TorchPVTTable parity gate FAILED: max_rel_err_m0={max_err_m0:.3e}, "
            f"max_rel_err_lp0={max_err_lp0:.3e} >= tol={tol:.1e}"
        )

    result = {
        "passed": True,
        "n_steady_prefix_checked": n_checked,
        "max_rel_err": max(max_err_m0, max_err_lp0),
        "max_rel_err_m0": max_err_m0,
        "max_rel_err_lp0": max_err_lp0,
        "tol": float(tol),
    }
    if verbose:
        print(
            f"[PVT PARITY PASS] checked={n_checked} steady-prefix {split} windows | "
            f"max_rel_err(m0_eos)={max_err_m0:.3e} | max_rel_err(linepack_kg[0])={max_err_lp0:.3e} < {tol:.1e}"
        )
    return result


run_pvt_parity_gate = verify_pvt_parity


class DSTIReconstructor(nn.Module):
    """Frozen differentiable float32 38-mode DST-I interior pressure reconstructor.

    Given endpoint pressures `P_ends` = [P_0, P_39] (..., 2) and 38 modal coefficients
    `mode_psi` (..., 38) in bar, reconstructs all 40 nodal pressures strictly in float32:
        P_chord_i = (1 - s_i) * P_0 + s_i * P_39,   s_i = i / 39
        P_{1..38} = P_chord_{1..38} + mode_psi @ Psi
    """

    def __init__(
        self,
        modal_basis_path: Union[str, Path],
        *,
        ortho_tol: float = 1.0e-12,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        path = Path(modal_basis_path)
        if not path.is_file():
            raise FileNotFoundError(f"modal_basis.npz not found: {path}")

        with np.load(path, allow_pickle=False) as mb:
            psi_f64 = np.asarray(mb["psi"], dtype=np.float64)
            basis_type = str(mb["basis_type"].item()) if "basis_type" in mb else "dst_i_orthonormal"

        if psi_f64.ndim != 2 or psi_f64.shape[0] != psi_f64.shape[1]:
            raise ValueError(f"Expected square 2-D modal basis Psi, got shape {psi_f64.shape}")

        n_modes = int(psi_f64.shape[0])
        n_nodes = n_modes + 2
        eye = np.eye(n_modes, dtype=np.float64)
        err_l = float(np.max(np.abs(psi_f64.T @ psi_f64 - eye)))
        err_r = float(np.max(np.abs(psi_f64 @ psi_f64.T - eye)))
        ortho_err = max(err_l, err_r)
        if not np.isfinite(ortho_err) or ortho_err >= float(ortho_tol):
            raise AssertionError(
                f"Modal basis orthonormality check failed: max ||Psi^T Psi - I||_inf = {ortho_err:.3e} >= {ortho_tol:.1e}"
            )

        self.modal_basis_path = str(path)
        self.basis_type = basis_type
        self.n_modes = n_modes
        self.n_nodes = n_nodes
        self.orthonormality_err = ortho_err

        self.register_buffer("psi", torch.tensor(psi_f64, dtype=torch.float64))
        self.register_buffer("psi_f32", torch.tensor(psi_f64, dtype=torch.float32))
        self.register_buffer("s_nodes", torch.linspace(0.0, 1.0, n_nodes, dtype=torch.float32))
        if verbose:
            print(
                f"[DST-I BASIS OK] type={basis_type} | shape={tuple(psi_f64.shape)} | "
                f"||Psi^T Psi - I||_inf={ortho_err:.3e}"
            )

    def forward(self, P_ends: torch.Tensor, mode_psi: torch.Tensor) -> torch.Tensor:
        """Reconstruct 40 nodal pressures `(..., 40)` in bar strictly in float32."""
        with torch.amp.autocast(device_type=P_ends.device.type, enabled=False):
            ends = P_ends.float()
            coeffs = mode_psi.float().to(device=ends.device)
            s = self.s_nodes.to(device=ends.device, dtype=torch.float32)
            psi = self.psi_f32.to(device=ends.device, dtype=torch.float32)

            p0 = ends[..., 0:1]
            p_last = ends[..., 1:2]
            chord = (1.0 - s) * p0 + s * p_last
            interior = chord[..., 1:-1] + torch.matmul(coeffs, psi)
            return torch.cat([p0, interior, p_last], dim=-1)


def warmup_alpha(epoch: int, e_start: int = 5, e_ramp: int = 10) -> float:
    """Linear physics-loss warmup schedule clip((epoch - e_start) / e_ramp, 0, 1)."""
    if int(e_ramp) <= 0:
        return 1.0 if int(epoch) >= int(e_start) else 0.0
    raw = (float(epoch) - float(e_start)) / float(e_ramp)
    return float(min(max(raw, 0.0), 1.0))


class PhysicsInformedLoss(nn.Module):
    """Five-term composite physics-informed surrogate objective:

        L_total = w1 * L_data
                + alpha_warm(e) * (w2 * L_mass + w3 * L_eos + w5 * L_grad)
                + w4 * L_modal

    All thermodynamic & continuity terms execute strictly in float32 (AMP disabled).
    Second-order `L_grad` executes only when `step_idx % grad_every_n_steps == 0`
    on at most `max_grad_samples` steady windows per batch, scaled by `grad_every_n_steps`
    (4.0 by default) to preserve unbiased expected gradient magnitude while cutting autograd
    overhead by ~75%. Unwraps DDP and `torch.compile` wrappers before invoking `raw_model`.
    """

    def __init__(
        self,
        pvt_table: TorchPVTTable,
        normalizer: PipelineNormalizer,
        w1: float = 1.0,
        w2: float = 0.25,
        w3: float = 0.5,
        w4: float = 1.0,
        w5: float = 0.1,
        e_start: int = 5,
        e_ramp: int = 10,
        huber_delta_bar: float = 0.5,
        steady_a_tau_thresh: float = 1.0e-12,
        grad_subsample_frac: float = 0.25,
        dt_s: float = 3600.0,
        mass_flow_scale_kg_s: float = 25.0,
        eos_rel_scale: float = 0.10,
        grad_num_probes: int = 2,
        grad_every_n_steps: int = 4,
        max_grad_samples: int = 32,
    ) -> None:
        super().__init__()
        self.pvt_table = pvt_table
        self.normalizer = normalizer
        self.w1 = float(w1)
        self.w2 = float(w2)
        self.w3 = float(w3)
        self.w4 = float(w4)
        self.w5 = float(w5)
        self.e_start = int(e_start)
        self.e_ramp = int(e_ramp)
        self.huber_delta_bar = float(huber_delta_bar)
        self.steady_a_tau_thresh = float(steady_a_tau_thresh)
        self.grad_subsample_frac = float(grad_subsample_frac)
        self.dt_s = float(dt_s)
        self.mass_flow_scale_kg_s = float(mass_flow_scale_kg_s)
        self.eos_rel_scale = float(eos_rel_scale)
        self.grad_num_probes = max(1, int(grad_num_probes))
        self.grad_every_n_steps = max(1, int(grad_every_n_steps))
        self.max_grad_samples = max(1, int(max_grad_samples))

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
        epoch: int,
        model: Optional[nn.Module] = None,
        compute_grad_penalty: bool = True,
        step_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        p_ends_pred = preds["P_ends_fut"].float()
        device = p_ends_pred.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            mode_dp_pred = preds["mode_dP_bar"].float()
            mode_psi_pred = preds["mode_psi"].float()
            delta_f_pred = preds["delta_F_seg"].float()
            lp_pred = preds["linepack_kg"].float()
            p_nodes_pred = preds["P_nodes_fut"].float()

            p_ends_true = batch["P_ends_fut"].to(device=device, dtype=torch.float32)
            mode_dp_true = batch["mode_dP_bar"].to(device=device, dtype=torch.float32)
            mode_psi_true = batch["mode_psi"].to(device=device, dtype=torch.float32)
            delta_f_true = batch["delta_F_seg"].to(device=device, dtype=torch.float32)
            lp_true = batch["linepack_kg"].to(device=device, dtype=torch.float32)
            u_fut = batch["U_fut"].to(device=device, dtype=torch.float32)
            theta_phys = batch["theta"].to(device=device, dtype=torch.float32)
            a_tau = batch["a_tau"].to(device=device, dtype=torch.float64)

            k_c = theta_phys[:, 1]
            eps_drift = theta_phys[:, 2]

            # 1. L_data: Smooth L1 / Huber (delta=0.5 bar) on endpoints + mode_dP + norm MSE on delta_F & linepack
            loss_p_ends = F.huber_loss(p_ends_pred, p_ends_true, delta=self.huber_delta_bar)
            loss_mode_dp = F.huber_loss(mode_dp_pred, mode_dp_true, delta=self.huber_delta_bar)
            loss_delta_f = F.mse_loss(
                self.normalizer.norm_delta_f(delta_f_pred),
                self.normalizer.norm_delta_f(delta_f_true),
            )
            loss_lp_head = F.mse_loss(
                self.normalizer.norm_linepack(lp_pred),
                self.normalizer.norm_linepack(lp_true),
            )
            L_data = loss_p_ends + loss_mode_dp + loss_delta_f + 0.25 * loss_lp_head

            # 2. L_modal: Physical-unit bar^2 Parseval energy error across all 38 orthonormal DST-I modes
            L_modal = torch.mean(torch.sum((mode_psi_pred - mode_psi_true) ** 2, dim=-1))

            # Warmup coefficient: when alpha_w == 0, evaluate L_eos & L_mass under no_grad()
            # so diagnostics stay exact without building unused thermodynamic autograd graphs.
            alpha_w = warmup_alpha(epoch, e_start=self.e_start, e_ramp=self.e_ramp)
            alpha_t = torch.tensor(alpha_w, device=device, dtype=torch.float32)
            phys_grad_ctx = nullcontext() if alpha_w > 0.0 else torch.no_grad()

            with phys_grad_ctx:
                # 3. L_eos: Differentiable GERG-2008 half-cell EOS linepack relative MSE vs ground-truth linepack_kg
                t_in_fut = u_fut[..., 1]
                t_out_fut = u_fut[..., 3]
                t_nodes = self.pvt_table.compute_nodal_temperature(t_in_fut, t_out_fut)
                m_eos_hat = self.pvt_table.compute_linepack_eos(
                    p_nodes_pred, t_in_fut, t_out_fut, k_c, t_nodes=t_nodes
                )
                lp_true_2d = lp_true[..., 0]
                rel_eos = (m_eos_hat - lp_true_2d) / torch.clamp(lp_true_2d.abs(), min=1.0e5)
                L_eos = torch.mean((rel_eos / self.eos_rel_scale) ** 2)

                # 4. L_mass: Finite-volume barotropic step continuity (meter-frame drift subtracted)
                p_mid_pa = 0.5 * (p_nodes_pred[:, 1:, :] + p_nodes_pred[:, :-1, :]) * 1.0e5
                t_mid_k = 0.5 * (t_nodes[:, 1:, :] + t_nodes[:, :-1, :])
                _, drho_dp = self.pvt_table.lookup(p_mid_pa, t_mid_k)
                v_kc = self.pvt_table.half_cell_volumes(k_c).unsqueeze(1)  # (B, 1, 40)
                dp_pa = (p_nodes_pred[:, 1:, :] - p_nodes_pred[:, :-1, :]) * 1.0e5
                dm_dt_baro = torch.sum(v_kc * drho_dp * dp_pa, dim=-1) / self.dt_s  # (B, 167) [kg/s]

                m_in_true = u_fut[:, 1:, 0] - eps_drift.unsqueeze(-1)
                m_out_true = u_fut[:, 1:, 2]
                net_flow_true = m_in_true - m_out_true
                L_mass = torch.mean(((dm_dt_baro - net_flow_true) / self.mass_flow_scale_kg_s) ** 2)

            # 5. L_grad: Subsampled steady-window (a_tau <= 1e-12) k_c isolation penalty
            # Guarded BEFORE torch.nonzero() to avoid GPU-CPU sync stalls on inactive steps.
            L_grad = torch.zeros((), device=device, dtype=torch.float32)
            grad_step_active = (step_idx is None) or (int(step_idx) % self.grad_every_n_steps == 0)

            if (
                compute_grad_penalty
                and grad_step_active
                and model is not None
                and alpha_w > 0.0
                and self.w5 > 0.0
            ):
                steady_idx = torch.nonzero(
                    a_tau <= self.steady_a_tau_thresh, as_tuple=False
                ).squeeze(-1)
                if steady_idx.numel() > 0:
                    n_steady = int(steady_idx.numel())
                    n_sub = min(
                        self.max_grad_samples,
                        max(1, int(math.ceil(self.grad_subsample_frac * float(n_steady)))),
                    )
                    perm = torch.randperm(n_steady, device=device)[:n_sub]
                    sub_idx = steady_idx[perm]

                    x_sub = self.normalizer.norm_x_hist(
                        batch["X_hist"][sub_idx].to(device=device, dtype=torch.float32)
                    )
                    p0_sub = batch["P_0_ends"][sub_idx].to(device=device, dtype=torch.float32)
                    u_sub = self.normalizer.norm_u_fut(
                        batch["U_fut"][sub_idx].to(device=device, dtype=torch.float32)
                    )
                    th_sub = theta_phys[sub_idx].detach().clone()
                    kc_sub = th_sub[:, 1].detach().clone().requires_grad_(True)
                    th_with_grad = torch.stack([th_sub[:, 0], kc_sub, th_sub[:, 2]], dim=-1)
                    th_norm_sub = self.normalizer.norm_theta(th_with_grad)

                    # Unwrap DDP (.module) and torch.compile (._orig_mod) so secondary
                    # steady-branch probing never conflicts with DDP reducer state or CUDA graphs.
                    raw_model = _unwrap_for_grad_penalty(model)
                    with _double_backward_safe_context(device):
                        out_sub = raw_model(x_sub, p0_sub, u_sub, th_norm_sub)
                        p_ends_sub = out_sub["P_ends_fut"].float()
                        n_out = float(p_ends_sub.shape[1] * p_ends_sub.shape[2])
                        grad_sq = torch.zeros((), device=device, dtype=torch.float32)
                        for _k_probe in range(self.grad_num_probes):
                            v_rad = torch.empty_like(p_ends_sub).bernoulli_(0.5).mul_(2.0).sub_(1.0)
                            (g_kc,) = torch.autograd.grad(
                                outputs=(p_ends_sub * v_rad).sum(),
                                inputs=(kc_sub,),
                                create_graph=True,
                                retain_graph=True,
                                allow_unused=True,
                            )
                            if g_kc is not None:
                                grad_sq = grad_sq + torch.mean((g_kc ** 2) / n_out)
                        grad_scale = (
                            float(self.grad_every_n_steps) if step_idx is not None else 1.0
                        )
                        L_grad = grad_scale * (grad_sq / float(self.grad_num_probes))

            if alpha_w > 0.0:
                total = (
                    self.w1 * L_data
                    + alpha_t * (self.w2 * L_mass + self.w3 * L_eos + self.w5 * L_grad)
                    + self.w4 * L_modal
                )
            else:
                total = self.w1 * L_data + self.w4 * L_modal

        return {
            "total": total,
            "L_data": L_data,
            "L_modal": L_modal,
            "L_eos": L_eos,
            "L_mass": L_mass,
            "L_grad": L_grad,
            "alpha_warm": alpha_t,
        }


__all__ = [
    "_double_backward_safe_context",
    "double_backward_safe_context",
    "TorchPVTTable",
    "verify_pvt_parity",
    "run_pvt_parity_gate",
    "DSTIReconstructor",
    "warmup_alpha",
    "PhysicsInformedLoss",
]

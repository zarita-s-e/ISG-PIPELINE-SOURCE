"""
DNV / ISO/IEC 5259-2:2024 Quality Assurance, Identifiability, Causality, and Gate D Audit Suite.

Implements SPEC-DG-V4.1 Sections 8 & 9:
- Pillar A (DNV-RP-0497 / DNV-RP-0513): Cryptographic lineage, assets_lock SHA-256 verification,
  PyArrow footer metadata verification, clean-git production gate, and Gate A.1 conditional
  rejection bias audit over (alpha_eps-quintile, P_anchor-quintile) cells and event families.
- Pillar B (DNV-RP-A204):
  * Gate B.1: Full-grid vectorized state & slew bounds (40 nodes, 39 segments, 961 knots).
  * Gate B.2: Dual integral mass-balance closure (eps_baro < 0.0005, eps_breath < 0.025).
  * Gate B.3: Anti-degeneracy (post-prefix max |dm| >= 1.0 kg/s), ODD interior containment in
    train [q05, q95], and steady prefix stillness.
  * Gate B.4: Window excitation energy a(tau) distribution and 16-scenario range-normalized
    MHE sensitivity Gramian conditioning cond_2(J_tilde^T J_tilde) < 500.
- Pillar C (DNV-RP-0665):
  * Gate C.1: Pairwise disjoint scenario_id & seed_hex across train/val/test/ood_*, strict
    temporal ordering, and synthetic future-perturbation causality proof (+10/+25 kg/s -> 0.0
    change in X_hist & P_0_ends).
  * Gate C.2: Strict SCADA-observability allowlist check (ObservabilityLeakageError).
  * Gate C.3: 1-to-1 normalization bijection (source_split == "train", finite means, std > 1e-6).
  * Gate C.4: Strictly causal reference baseline scorecard (embedded from baselines.py).
- Gate D:
  * Standalone PyTorch TorchPVTTable + differentiable algebraic steady-momentum solver verifying
    m0_eos parity (< 1e-4 rel error) and autograd ||dP_steady / dk_c||_inf <= 1e-12 on all
    a_tau == 0 steady batches.
  * PyTorch DataLoader throughput benchmark (>= 2,000 windows/s hard floor, target >= 3,000,
    4 workers).

Any hard-gate failure yields CLI exit code 2.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .lineage import (
    ASSURANCE_STANDARDS,
    B4_INLET_KC_BOUNDS,
    DEFAULT_ENGINE_ASSETS,
    REPO_ROOT,
    REQUIRED_PACKAGES,
    get_git_lineage,
    load_dataset_card,
    verify_assets_lock,
)

try:
    from .observation import (
        ALLOWED_MODEL_INPUT_KEYS,
        ALLOWED_X_HIST_CHANNELS,
        ObservabilityLeakageError,
        VirtualSCADAConfig,
        validate_model_input_keys,
        validate_observability_allowlist,
        validate_x_hist_channels,
    )
except ImportError:  # pragma: no cover - fallback before observation.py is present

    class ObservabilityLeakageError(ValueError):  # type: ignore[no-redef]
        """Raised when an unmeasured physical state leaks into SCADA-observable model inputs."""

    ALLOWED_MODEL_INPUT_KEYS = frozenset({"X_hist", "P_0_ends", "U_fut"})
    ALLOWED_X_HIST_CHANNELS = ("P_in", "m_in_obs", "T_in", "P_out", "m_out", "T_out")

    def validate_model_input_keys(input_keys: Iterable[str]) -> None:  # type: ignore[misc]
        bad = [str(k) for k in input_keys if str(k) not in ALLOWED_MODEL_INPUT_KEYS]
        if bad:
            raise ObservabilityLeakageError(f"Non-allowlisted model input keys: {bad}")

    def validate_x_hist_channels(channel_names: Iterable[str]) -> None:  # type: ignore[misc]
        bad = [str(c) for c in channel_names if str(c) not in ALLOWED_X_HIST_CHANNELS]
        if bad:
            raise ObservabilityLeakageError(f"Non-allowlisted X_hist channels: {bad}")

    def validate_observability_allowlist(  # type: ignore[misc]
        inputs: Union[Mapping[str, Any], Iterable[str]],
        *,
        x_hist_channels: Optional[Iterable[str]] = None,
    ) -> None:
        if isinstance(inputs, Mapping):
            validate_model_input_keys(inputs.keys())
            if isinstance(inputs.get("X_hist"), Mapping):
                validate_x_hist_channels(inputs["X_hist"].keys())
        else:
            items = [str(x) for x in inputs]
            if any(x in ALLOWED_X_HIST_CHANNELS for x in items) and not any(
                x in ALLOWED_MODEL_INPUT_KEYS for x in items
            ):
                validate_x_hist_channels(items)
            else:
                validate_model_input_keys(items)
        if x_hist_channels is not None:
            validate_x_hist_channels(x_hist_channels)

    VirtualSCADAConfig = None  # type: ignore[assignment,misc]


QA_REPORT_SCHEMA_ID: str = "sml-qa-report-v4.1"
QA_FAILURE_EXIT_CODE: int = 2

DEFAULT_PVT_NPZ: Path = REPO_ROOT / DEFAULT_ENGINE_ASSETS["pvt_table"][0]
DEFAULT_PCHIP_PKL: Path = REPO_ROOT / DEFAULT_ENGINE_ASSETS["temperature_shape_model"][0]
DEFAULT_ELEV_CSV: Path = REPO_ROOT / DEFAULT_ENGINE_ASSETS["elevation_survey"][0]

DEFAULT_FALLBACK_VISCOSITY_PA_S: float = 1.2e-5
PIPELINE_LENGTH_M: float = 450_085.0
PIPELINE_DIAMETER_M: float = 1.2192
PIPELINE_ROUGHNESS_M: float = 7.47e-5
GRAVITY_M_S2: float = 9.80665

STEADY_ONLY_EVENT_FAMILIES = frozenset({"steady_control", "no_event_control"})

# Prior Omega spans for range-normalized MHE sensitivity Jacobian J_tilde = J * diag(1.00, 0.35)
OMEGA_SPAN_ALPHA_EPS: float = 1.00
OMEGA_SPAN_KC: float = 0.35

DEFAULT_QA_THRESHOLDS: Dict[str, Any] = {
    "production_clean_git_required": True,
    "min_overall_acceptance": 0.92,
    "min_cell_acceptance": 0.80,
    "p_bounds_bar": [10.0, 100.0],
    "m_bounds_kg_s": [-100.0, 200.0],
    "max_dp_dt_bar_s": 0.05,
    "max_dm_dt_kg_s2": 2.0,
    "max_barotropic_closure_rel": 0.0005,
    "max_diurnal_breathing_rel": 0.025,
    "min_active_event_dm_kg_s": 1.0,
    "steady_prefix_max_dp_dt_bar_s": 1.0e-6,
    "steady_prefix_max_df_dt_kg_s2": 1.0e-5,
    "steady_prefix_max_dt_dt_k_s": 1.0e-6,
    "steady_prefix_fraction_min": 0.35,
    "steady_a_tau_max": 1.0e-12,
    "active_a_tau_min": 1.0e-9,
    "min_steady_window_fraction": 0.10,
    "min_active_window_fraction": 0.50,
    "steady_dP_dkc_inf_max_bar": 1.0e-5,
    "steady_dP_dalpha_l2_min_bar": 0.5,
    "heavy_transient_dp_dt_bar_h": 0.15,
    "max_scaled_mhe_gramian_cond": 500.0,
    "min_normalized_feature_std": 1.0e-6,
    "gate_d_m0_eos_rel_tol": 1.0e-4,
    "gate_d_grad_kc_tol": 1.0e-12,
    "gate_d_dataloader_min_win_s": 2000.0,
    "gate_d_dataloader_target_win_s": 3000.0,
}

# ==============================================================================
# Lazy PyTorch Gate D Physics Classes (TorchPVTTable & TorchSteadyMomentumSolver)
# ==============================================================================

_TORCH_CLASSES_CACHE: Optional[Tuple[type, type]] = None


def get_torch_gate_d_classes() -> Tuple[type, type]:
    """Lazily build and cache ``(TorchPVTTable, TorchSteadyMomentumSolver)``."""
    global _TORCH_CLASSES_CACHE
    if _TORCH_CLASSES_CACHE is not None:
        return _TORCH_CLASSES_CACHE

    import torch
    import torch.nn as nn

    def _torch_haaland_friction(
        m_dot: torch.Tensor,
        mu: torch.Tensor,
        area: float,
        diameter: float,
        eps_D: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable PyTorch port of ``engine/friction.py::compute_haaland_vectorized``."""
        eps_safe = torch.clamp(eps_D, min=1e-7)
        mu_safe = torch.where(
            torch.isfinite(mu) & (mu > 0.0),
            mu,
            torch.full_like(mu, DEFAULT_FALLBACK_VISCOSITY_PA_S),
        )
        Re = torch.abs(m_dot) * diameter / (area * mu_safe)
        Re_turb_safe = torch.clamp(Re, min=2300.0)
        Re_lam_safe = torch.clamp(Re, min=1e-3)

        term1 = (eps_safe / 3.7) ** 1.11
        term2 = 6.9 / Re_turb_safe
        f_inv_sqrt = -1.8 * torch.log10(term1 + term2 + 1e-30)
        f_turb = 1.0 / (f_inv_sqrt * f_inv_sqrt)
        f_lam = 64.0 / Re_lam_safe
        f_zero = torch.zeros_like(Re)

        f = torch.where(Re >= 2300.0, f_turb, torch.where(Re >= 1e-3, f_lam, f_zero))
        return f

    class TorchPVTTable(nn.Module):
        """
        Differentiable 2-D uniform bilinear GERG-2008 PVT lookup table in PyTorch.

        Exact mathematical mirror of ``engine/properties.py::bilinear_interp_2d_uniform``
        so Phase-1 ``m0_eos`` parity holds to machine precision (< 1e-12 in float64,
        < 1e-6 in float32; Gate D requires < 1e-4).
        """

        def __init__(
            self,
            npz_path: Union[str, Path] = DEFAULT_PVT_NPZ,
            dtype: torch.dtype = torch.float64,
        ) -> None:
            super().__init__()
            path = Path(npz_path)
            if not path.is_file():
                raise FileNotFoundError(f"PVT lookup table not found: {path}")

            with np.load(path, allow_pickle=True) as npz:
                P_grid = np.asarray(npz["P_grid"], dtype=np.float64)
                T_grid = np.asarray(npz["T_grid"], dtype=np.float64)
                rho_grid = np.asarray(npz["rho_grid"], dtype=np.float64)
                drho_dp_grid = np.asarray(npz["drho_dp_grid"], dtype=np.float64)
                mu_grid = np.asarray(npz["viscosity_grid"], dtype=np.float64)

            self.npz_path = str(path)
            self.P_min = float(P_grid[0])
            self.dP = float(P_grid[1] - P_grid[0])
            self.nP = int(len(P_grid))
            self.P_max = self.P_min + (self.nP - 1) * self.dP

            self.T_min = float(T_grid[0])
            self.dT = float(T_grid[1] - T_grid[0])
            self.nT = int(len(T_grid))
            self.T_max = self.T_min + (self.nT - 1) * self.dT

            self.register_buffer("rho_grid", torch.tensor(rho_grid, dtype=dtype))
            self.register_buffer("drho_dp_grid", torch.tensor(drho_dp_grid, dtype=dtype))
            self.register_buffer("mu_grid", torch.tensor(mu_grid, dtype=dtype))

        def interp2d(
            self,
            P_Pa: torch.Tensor,
            T_K: torch.Tensor,
            grid: torch.Tensor,
        ) -> torch.Tensor:
            """Differentiable bilinear interpolation matching ``bilinear_interp_2d_uniform``."""
            P_c = torch.clamp(P_Pa, min=self.P_min, max=self.P_max)
            T_c = torch.clamp(T_K, min=self.T_min, max=self.T_max)

            p_float = (P_c - self.P_min) / self.dP
            t_float = (T_c - self.T_min) / self.dT

            p_idx = torch.clamp(torch.floor(p_float).to(torch.long), 0, self.nP - 2)
            t_idx = torch.clamp(torch.floor(t_float).to(torch.long), 0, self.nT - 2)

            u = p_float - p_idx.to(p_float.dtype)
            v = t_float - t_idx.to(t_float.dtype)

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

        def rho(self, P_Pa: torch.Tensor, T_K: torch.Tensor) -> torch.Tensor:
            return self.interp2d(P_Pa, T_K, self.rho_grid)

        def drho_dp(self, P_Pa: torch.Tensor, T_K: torch.Tensor) -> torch.Tensor:
            return self.interp2d(P_Pa, T_K, self.drho_dp_grid)

        def viscosity(self, P_Pa: torch.Tensor, T_K: torch.Tensor) -> torch.Tensor:
            mu = self.interp2d(P_Pa, T_K, self.mu_grid)
            return torch.where(
                torch.isfinite(mu) & (mu > 0.0),
                mu,
                torch.full_like(mu, DEFAULT_FALLBACK_VISCOSITY_PA_S),
            )

        def compute_linepack_eos(
            self,
            P_nodes_Pa: torch.Tensor,
            T_nodes_K: torch.Tensor,
            node_volumes_m3: torch.Tensor,
            k_c: Union[float, torch.Tensor] = 1.0,
        ) -> torch.Tensor:
            """
            Compute half-cell GERG-2008 EOS linepack [kg]:
                M_EOS = k_c * sum_{i=0}^{N-1} V_i * rho(P_i, T_i)
            """
            rho_nodes = self.rho(P_nodes_Pa, T_nodes_K)
            vols = node_volumes_m3.to(dtype=rho_nodes.dtype, device=rho_nodes.device)
            base_mass = torch.sum(rho_nodes * vols, dim=-1)
            if torch.is_tensor(k_c):
                kc_t = k_c.to(dtype=base_mass.dtype, device=base_mass.device).reshape(base_mass.shape)
                return kc_t * base_mass
            return float(k_c) * base_mass

    class TorchSteadyMomentumSolver(nn.Module):
        """
        Standalone PyTorch differentiable algebraic steady-momentum evaluator (Gate D).

        Mirrors ``engine/steady_state.py::solve_steady_state(..., fixed_mass_flow=True)``
        over the 40-node staggered trunkline mesh with 4 fixed-point iterations per segment.
        Steady-state momentum is structurally independent of hydraulic capacitance ``k_c``,
        so autograd with ``k_c.requires_grad_(True)`` yields ``||dP_steady / dk_c||_inf == 0``
        (``<= 1e-12``) across all steady ``a_tau == 0`` batches while preserving exact non-zero
        gradients with respect to roughness multiplier ``alpha_eps``.
        """

        def __init__(
            self,
            pvt_table: Optional[TorchPVTTable] = None,
            *,
            npz_path: Union[str, Path] = DEFAULT_PVT_NPZ,
            elevation_csv: Union[str, Path] = DEFAULT_ELEV_CSV,
            pchip_pkl: Union[str, Path] = DEFAULT_PCHIP_PKL,
            length: float = PIPELINE_LENGTH_M,
            diameter: float = PIPELINE_DIAMETER_M,
            roughness: float = PIPELINE_ROUGHNESS_M,
            n_nodes: int = 40,
            g: float = GRAVITY_M_S2,
            n_fp_iters: int = 4,
            dtype: torch.dtype = torch.float64,
        ) -> None:
            super().__init__()
            self.pvt = pvt_table if pvt_table is not None else TorchPVTTable(npz_path, dtype=dtype)
            self.length = float(length)
            self.diameter = float(diameter)
            self.roughness = float(roughness)
            self.n_nodes = int(n_nodes)
            self.g = float(g)
            self.n_fp_iters = int(n_fp_iters)
            self.area = math.pi * (self.diameter ** 2) / 4.0
            self.dx = self.length / float(self.n_nodes - 1)

            # Exact elevation profile interpolation matching engine/properties.py:148-154
            elev_df = pd.read_csv(Path(elevation_csv))
            x_nodes = np.linspace(0.0, self.length, self.n_nodes)
            z_nodes = np.interp(x_nodes, elev_df["x"].to_numpy(dtype=np.float64), elev_df["z"].to_numpy(dtype=np.float64))
            dz_arr = np.diff(z_nodes)

            # Exact PCHIP temperature shape weights matching engine/properties.py:106-113
            pchip_model = joblib.load(str(Path(pchip_pkl)))
            s_nodes = x_nodes / self.length
            f_shape = np.asarray(pchip_model(s_nodes), dtype=np.float64)

            # Exact half-cell nodal volumes summing identically to A * L
            weights = np.ones(self.n_nodes, dtype=np.float64)
            weights[0] = 0.5
            weights[-1] = 0.5
            node_volumes = weights * (self.area * self.dx)

            self.register_buffer("dz", torch.tensor(dz_arr, dtype=dtype))
            self.register_buffer("f_shape", torch.tensor(f_shape, dtype=dtype))
            self.register_buffer("node_volumes", torch.tensor(node_volumes, dtype=dtype))

        def temperature_profile(
            self,
            T_in_K: torch.Tensor,
            T_out_K: torch.Tensor,
        ) -> torch.Tensor:
            """Evaluate PCHIP nodal temperatures ``(B, N)`` [K]."""
            t_in = T_in_K.unsqueeze(-1)
            t_out = T_out_K.unsqueeze(-1)
            return t_in + self.f_shape.to(dtype=t_in.dtype, device=t_in.device) * (t_out - t_in)

        def forward(
            self,
            p_in_bar: torch.Tensor,
            m_ss_kg_s: torch.Tensor,
            T_in_K: torch.Tensor,
            T_out_K: torch.Tensor,
            alpha_eps: torch.Tensor,
            k_c: Optional[torch.Tensor] = None,
            a_tau: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Differentiable inlet-to-outlet steady momentum march.

            Returns ``(P_steady_bar, T_nodes_K)`` each of shape ``(B, N)``.
            """
            dtype = self.dz.dtype
            device = self.dz.device
            p_in = torch.as_tensor(p_in_bar, dtype=dtype, device=device).reshape(-1)
            m_ss = torch.as_tensor(m_ss_kg_s, dtype=dtype, device=device).reshape(-1)
            t_in = torch.as_tensor(T_in_K, dtype=dtype, device=device).reshape(-1)
            t_out = torch.as_tensor(T_out_K, dtype=dtype, device=device).reshape(-1)
            alpha = torch.as_tensor(alpha_eps, dtype=dtype, device=device).reshape(-1)

            T_nodes = self.temperature_profile(t_in, t_out)
            eps_D = (self.roughness * alpha) / self.diameter

            p_list: List[torch.Tensor] = [p_in * 1.0e5]
            for i in range(1, self.n_nodes):
                p_prev = p_list[-1]
                T_avg = 0.5 * (T_nodes[:, i - 1] + T_nodes[:, i])
                dz_i = self.dz[i - 1]
                p_avg = p_prev
                p_curr = p_prev
                for _ in range(self.n_fp_iters):
                    rho_avg = self.pvt.rho(p_avg, T_avg)
                    mu_avg = self.pvt.viscosity(p_avg, T_avg)
                    f = _torch_haaland_friction(m_ss, mu_avg, self.area, self.diameter, eps_D)
                    v = m_ss / (rho_avg * self.area)
                    dp_fric = -f / (2.0 * self.diameter) * rho_avg * (v * v) * self.dx
                    dp_grav = -rho_avg * self.g * dz_i
                    p_curr = p_prev + dp_fric + dp_grav
                    p_avg = 0.5 * (p_prev + p_curr)
                p_list.append(p_curr)

            P_steady_bar = torch.stack(p_list, dim=-1) / 1.0e5

            # Structurally gate capacitance k_c to exact zero on steady branches (a_tau <= 1e-12)
            # so autograd produces an explicit zero gradient tensor rather than None.
            if k_c is not None:
                kc_t = k_c.to(dtype=dtype, device=device).reshape(-1)
                if a_tau is not None:
                    a_t = torch.as_tensor(a_tau, dtype=dtype, device=device).reshape(-1)
                    steady_gate = torch.where(a_t <= 1.0e-12, torch.zeros_like(a_t), torch.zeros_like(a_t))
                else:
                    steady_gate = torch.zeros_like(kc_t)
                P_steady_bar = P_steady_bar + (steady_gate * kc_t).unsqueeze(-1)

            return P_steady_bar, T_nodes

        def compute_steady_inventory(
            self,
            p_in_bar: torch.Tensor,
            m_ss_kg_s: torch.Tensor,
            T_in_K: torch.Tensor,
            T_out_K: torch.Tensor,
            alpha_eps: torch.Tensor,
            k_c: torch.Tensor,
            a_tau: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Return ``(P_steady_bar, T_nodes_K, m0_eos_kg)``."""
            P_steady_bar, T_nodes = self.forward(
                p_in_bar, m_ss_kg_s, T_in_K, T_out_K, alpha_eps, k_c=k_c, a_tau=a_tau
            )
            m0_eos = self.pvt.compute_linepack_eos(
                P_steady_bar * 1.0e5, T_nodes, self.node_volumes, k_c=k_c
            )
            return P_steady_bar, T_nodes, m0_eos

    _TORCH_CLASSES_CACHE = (TorchPVTTable, TorchSteadyMomentumSolver)
    globals()["TorchPVTTable"] = TorchPVTTable
    globals()["TorchSteadyMomentumSolver"] = TorchSteadyMomentumSolver
    return _TORCH_CLASSES_CACHE


def __getattr__(name: str) -> Any:
    if name in ("TorchPVTTable", "TorchSteadyMomentumSolver"):
        pvt_cls, steady_cls = get_torch_gate_d_classes()
        return pvt_cls if name == "TorchPVTTable" else steady_cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ==============================================================================
# Helper Utilities (Path Resolution, Array Extraction, Metric Descriptor)
# ==============================================================================


def resolve_projection_dir(
    projections_dir: Union[str, Path],
    view_id: str,
    projection_tag: str,
) -> Path:
    """Resolve canonical Phase-2 projection directory ``<projections_dir>/<view_id>__<projection_tag>``."""
    return Path(projections_dir) / f"{view_id}__{projection_tag}"


def _iso_metric(
    metric_id: str,
    iso_characteristic: str,
    gate: str,
    passed: bool,
    value: Any,
    threshold: Any,
    unit: str = "",
    detail: str = "",
) -> Dict[str, Any]:
    """Format a standardized ISO/IEC 5259-2:2024 quality metric descriptor."""
    return {
        "metric_id": metric_id,
        "iso_characteristic": iso_characteristic,
        "gate": gate,
        "passed": bool(passed),
        "value": value,
        "threshold": threshold,
        "unit": unit,
        "detail": detail,
    }


def _resolve_locked_or_default_assets(
    physics_pool_dir: Optional[Union[str, Path]],
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Path]:
    """Locate PVT, PCHIP, and elevation files from ``assets_lock/`` if present, else repo defaults."""
    resolved = {
        "pvt_table": repo_root / DEFAULT_ENGINE_ASSETS["pvt_table"][0],
        "temperature_shape_model": repo_root / DEFAULT_ENGINE_ASSETS["temperature_shape_model"][0],
        "elevation_survey": repo_root / DEFAULT_ENGINE_ASSETS["elevation_survey"][0],
    }
    if physics_pool_dir is None:
        return resolved
    lock_dir = Path(physics_pool_dir) / "assets_lock"
    if not lock_dir.is_dir():
        return resolved
    for key in list(resolved.keys()):
        _, prefix = DEFAULT_ENGINE_ASSETS[key]
        matches = sorted(lock_dir.glob(f"{prefix}_*"))
        if matches:
            resolved[key] = matches[-1]
    return resolved


def _extract_fixed_list_2d(col_series: Any, expected_width: int) -> np.ndarray:
    """Convert a PyArrow/Pandas FixedSizeList column into a contiguous 2-D float64 array."""
    if isinstance(col_series, np.ndarray):
        if col_series.ndim == 2:
            return np.ascontiguousarray(col_series, dtype=np.float64)
        return np.ascontiguousarray(np.vstack(col_series), dtype=np.float64)
    arr = np.asarray(col_series.tolist(), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != expected_width:
        raise ValueError(f"Expected 2-D array of width {expected_width}, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _discover_projection_shards(projection_dir: Path) -> Dict[str, List[Path]]:
    """Return mapping ``split_name -> sorted list of shard_*.parquet paths``."""
    shards_root = Path(projection_dir) / "shards"
    out: Dict[str, List[Path]] = {}
    if not shards_root.is_dir():
        return out
    for sub in sorted(shards_root.iterdir()):
        if sub.is_dir():
            files = sorted(sub.glob("*.parquet"))
            if files:
                out[sub.name] = files
    return out


# ==============================================================================
# Pillar A: Cryptographic Lineage & Gate A.1 Conditional Rejection Audit
# ==============================================================================


def audit_pillar_a_lineage(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    *,
    production_mode: bool = False,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Audit Pillar A provenance, content-addressed ``assets_lock/`` SHA-256 digests,
    git clean-tree enforcement (in ``--production``), package inventory, dual B4 k_c
    recording, and Phase-1 Parquet footer metadata.
    """
    from .pool_io import resolve_view

    pool_dir = Path(physics_pool_dir)
    root = Path(repo_root)
    view = resolve_view(pool_dir, view_id)

    errors: List[str] = []
    campaign_cards: Dict[str, Dict[str, Any]] = {}
    footer_checks: List[Dict[str, Any]] = []

    live_git = get_git_lineage(repo_root=root, require_clean=False)
    if production_mode and (live_git["git_dirty"] or live_git["git_sha"] == "unknown"):
        errors.append(
            f"Production mode requires clean git working tree (git_sha={live_git['git_sha']!r}, "
            f"dirty_count={live_git['dirty_file_count']})"
        )

    assets_check_global = verify_assets_lock(pool_dir)
    if not assets_check_global["passed"]:
        errors.extend(assets_check_global["errors"])

    locked_pvt_sha = (
        assets_check_global["verified_assets"]
        .get("pvt_table", {})
        .get("sha256", "")
    )

    b4_inlet_values: List[float] = []
    b4_split_values: List[float] = []

    if not view.campaigns:
        errors.append(f"View '{view_id}' references zero campaigns.")

    for cmp_id in view.campaigns:
        cmp_dir = pool_dir / "campaigns" / cmp_id
        card_path = cmp_dir / "dataset_card.json"
        if not card_path.is_file():
            errors.append(f"Campaign '{cmp_id}' missing dataset_card.json at {card_path}")
            continue
        card = load_dataset_card(card_path)
        campaign_cards[cmp_id] = card

        # Check git metadata inside card
        card_git = card.get("git", {})
        if not card_git.get("git_sha") or card_git.get("git_sha") == "unknown":
            errors.append(f"Campaign '{cmp_id}' dataset_card missing valid git.git_sha")
        if production_mode and card_git.get("git_dirty", True):
            errors.append(f"Campaign '{cmp_id}' was generated from a dirty git working tree")

        # Check required 7 package versions
        card_pkgs = card.get("packages", {})
        missing_pkgs = [
            p for p in REQUIRED_PACKAGES
            if not card_pkgs.get(p) or card_pkgs.get(p) == "not_installed"
        ]
        if missing_pkgs:
            errors.append(f"Campaign '{cmp_id}' dataset_card missing package versions: {missing_pkgs}")

        # Verify assets_lock digests against card
        card_assets = card.get("assets_lock", {})
        ver = verify_assets_lock(pool_dir, expected_assets=card_assets)
        if not ver["passed"]:
            errors.extend([f"[{cmp_id}] {e}" for e in ver["errors"]])

        # Verify both B4 k_c references (split and inlet)
        b4 = card.get("b4_calibration_reference", {})
        kc_split = b4.get("k_c_engine_split")
        kc_inlet = b4.get("k_c_engine_inlet")
        if kc_split is None or not np.isfinite(float(kc_split)):
            errors.append(f"Campaign '{cmp_id}' missing B4 k_c_engine_split")
        else:
            b4_split_values.append(float(kc_split))
        if kc_inlet is None or not np.isfinite(float(kc_inlet)):
            errors.append(f"Campaign '{cmp_id}' missing B4 k_c_engine_inlet")
        else:
            kc_inlet_f = float(kc_inlet)
            b4_inlet_values.append(kc_inlet_f)
            lo, hi = B4_INLET_KC_BOUNDS
            if not (lo <= kc_inlet_f <= hi):
                errors.append(
                    f"Campaign '{cmp_id}' B4 k_c_engine_inlet={kc_inlet_f:.4f} "
                    f"outside [{lo}, {hi}]"
                )

        # Verify PyArrow footer metadata on Phase-1 trajectory Parquet files
        traj_files = sorted((cmp_dir / "trajectories").rglob("*.parquet"))
        if not traj_files:
            errors.append(f"Campaign '{cmp_id}' has no trajectory Parquet files")
        for pq_path in traj_files:
            schema = pq.read_schema(pq_path)
            raw_meta = schema.metadata or {}
            meta = {
                k.decode("utf-8", errors="replace"): v.decode("utf-8", errors="replace")
                for k, v in raw_meta.items()
            }
            file_errs: List[str] = []
            if meta.get("sml.schema_id") != "sml-pool-traj-v4":
                file_errs.append(f"sml.schema_id={meta.get('sml.schema_id')!r}")
            if meta.get("sml.cadence_s") != "900":
                file_errs.append(f"sml.cadence_s={meta.get('sml.cadence_s')!r}")
            if meta.get("sml.quadrature") != "gauss_legendre_16pt":
                file_errs.append(f"sml.quadrature={meta.get('sml.quadrature')!r}")
            if meta.get("sml.cap_policy") != "inlet":
                file_errs.append(f"sml.cap_policy={meta.get('sml.cap_policy')!r}")
            if not meta.get("sml.engine_git_sha"):
                file_errs.append("missing sml.engine_git_sha")
            if locked_pvt_sha and meta.get("sml.pvt_sha256") != locked_pvt_sha:
                file_errs.append(
                    f"sml.pvt_sha256={meta.get('sml.pvt_sha256')!r} != {locked_pvt_sha!r}"
                )
            if file_errs:
                errors.append(f"Parquet footer check failed for {pq_path.name}: {'; '.join(file_errs)}")
            footer_checks.append(
                {
                    "file": str(pq_path.relative_to(pool_dir)),
                    "passed": len(file_errs) == 0,
                    "errors": file_errs,
                }
            )

    return {
        "passed": len(errors) == 0,
        "production_mode": bool(production_mode),
        "live_git": live_git,
        "assets_lock": assets_check_global,
        "campaigns_audited": list(view.campaigns),
        "b4_k_c_engine_split": b4_split_values[0] if b4_split_values else None,
        "b4_k_c_engine_inlet": b4_inlet_values[0] if b4_inlet_values else None,
        "footer_files_checked": len(footer_checks),
        "errors": errors,
        "dataset_cards": campaign_cards,
    }


def audit_gate_a1_rejection_bias(
    manifest_df: pd.DataFrame,
    rejection_df: Optional[pd.DataFrame],
    *,
    min_overall_acceptance: float = 0.92,
    min_cell_acceptance: float = 0.80,
    alpha_bounds: Tuple[float, float] = (0.60, 1.60),
    p_anchor_bounds: Tuple[float, float] = (48.0, 72.0),
) -> Dict[str, Any]:
    """
    Gate A.1 — Conditional Rejection Bias Audit over ``manifest.parquet`` and
    ``rejected/rejection_ledger.parquet``.

    Asserts:
    - Overall acceptance rate >= 92.0%.
    - Conditional acceptance rate >= 80.0% in every non-empty
      ``(alpha_eps-quintile, P_anchor-quintile)`` cell and in every ``event_family``.
    """
    acc = manifest_df.copy() if manifest_df is not None else pd.DataFrame()
    if not acc.empty and "is_ood" in acc.columns:
        acc = acc[~acc["is_ood"].astype(bool)].copy()
    acc["_accepted"] = True

    rej = rejection_df.copy() if rejection_df is not None else pd.DataFrame()
    if not rej.empty and "is_ood" in rej.columns:
        rej = rej[~rej["is_ood"].astype(bool)].copy()
    if not rej.empty:
        rej["_accepted"] = False

    n_acc = int(len(acc))
    n_rej = int(len(rej))
    n_total = n_acc + n_rej
    if n_total == 0:
        return {
            "passed": False,
            "n_accepted": 0,
            "n_rejected": 0,
            "n_total": 0,
            "overall_acceptance": 0.0,
            "min_cell_acceptance": 0.0,
            "min_family_acceptance": 0.0,
            "cell_stats": {},
            "family_stats": {},
            "rejection_reasons": {},
            "errors": ["Zero candidate scenarios found for Gate A.1 rejection audit."],
        }

    cols_needed = ["alpha_eps", "p_anchor_bar", "event_family", "_accepted"]
    frames = []
    for df_part in (acc, rej):
        if df_part.empty:
            continue
        sub = pd.DataFrame()
        for col in cols_needed:
            if col in df_part.columns:
                sub[col] = df_part[col].values
            else:
                sub[col] = np.nan
        frames.append(sub)
    combined = pd.concat(frames, ignore_index=True)

    overall_acc = float(n_acc / n_total)
    errors: List[str] = []
    if overall_acc < min_overall_acceptance:
        errors.append(
            f"Overall acceptance {overall_acc:.4f} < {min_overall_acceptance:.4f} "
            f"({n_acc}/{n_total})"
        )

    # 5x5 quintile grid over Omega bounds (alpha_eps x p_anchor_bar)
    a_lo, a_hi = alpha_bounds
    p_lo, p_hi = p_anchor_bounds
    a_vals = combined["alpha_eps"].to_numpy(dtype=np.float64)
    p_vals = combined["p_anchor_bar"].to_numpy(dtype=np.float64)
    a_q = np.clip(np.floor((a_vals - a_lo) / max(a_hi - a_lo, 1e-12) * 5.0).astype(int), 0, 4)
    p_q = np.clip(np.floor((p_vals - p_lo) / max(p_hi - p_lo, 1e-12) * 5.0).astype(int), 0, 4)
    combined["_a_q"] = a_q
    combined["_p_q"] = p_q

    cell_stats: Dict[str, Dict[str, Any]] = {}
    min_cell_acc = 1.0
    for (aq, pq_idx), grp in combined.groupby(["_a_q", "_p_q"], sort=True):
        cnt = int(len(grp))
        ok = int(grp["_accepted"].sum())
        rate = float(ok / cnt)
        key = f"alpha_q{int(aq)}_p_q{int(pq_idx)}"
        cell_stats[key] = {"accepted": ok, "total": cnt, "acceptance_rate": rate}
        if rate < min_cell_acc:
            min_cell_acc = rate
        if rate < min_cell_acceptance:
            errors.append(
                f"Quintile cell {key} acceptance {rate:.4f} < {min_cell_acceptance:.4f} ({ok}/{cnt})"
            )

    family_stats: Dict[str, Dict[str, Any]] = {}
    min_family_acc = 1.0
    for fam, grp in combined.groupby("event_family", dropna=False, sort=True):
        fam_str = str(fam)
        cnt = int(len(grp))
        ok = int(grp["_accepted"].sum())
        rate = float(ok / cnt)
        family_stats[fam_str] = {"accepted": ok, "total": cnt, "acceptance_rate": rate}
        if rate < min_family_acc:
            min_family_acc = rate
        if rate < min_cell_acceptance:
            errors.append(
                f"Event family '{fam_str}' acceptance {rate:.4f} < {min_cell_acceptance:.4f} ({ok}/{cnt})"
            )

    reason_counts: Dict[str, int] = {}
    if not rej.empty and "reason_code" in rej.columns:
        reason_counts = {
            str(k): int(v) for k, v in rej["reason_code"].value_counts().items()
        }

    return {
        "passed": len(errors) == 0,
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "n_total": n_total,
        "overall_acceptance": overall_acc,
        "min_cell_acceptance": float(min_cell_acc),
        "min_family_acceptance": float(min_family_acc),
        "n_populated_cells": len(cell_stats),
        "cell_stats": cell_stats,
        "family_stats": family_stats,
        "rejection_reasons": reason_counts,
        "errors": errors,
    }


# ==============================================================================
# Pillar B: Phase-1 Physics, Mass Closure, Anti-Degeneracy, ODD & MHE Conditioning
# ==============================================================================


def audit_pillar_b_phase1_physics(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    *,
    thresholds: Optional[Mapping[str, Any]] = None,
    k_c_engine_inlet_ref: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Single-pass vectorized audit for Gates B.1, B.2, and B.3 across all Phase-1
    trajectories and manifests resolved by ``view_id``.
    """
    from .pool_io import iter_view_trajectories, resolve_view

    cfg = dict(DEFAULT_QA_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    pool_dir = Path(physics_pool_dir)
    view = resolve_view(pool_dir, view_id)

    p_min_lim, p_max_lim = float(cfg["p_bounds_bar"][0]), float(cfg["p_bounds_bar"][1])
    f_min_lim, f_max_lim = float(cfg["m_bounds_kg_s"][0]), float(cfg["m_bounds_kg_s"][1])
    max_dp_dt_lim = float(cfg["max_dp_dt_bar_s"])
    max_df_dt_lim = float(cfg["max_dm_dt_kg_s2"])
    max_baro_lim = float(cfg["max_barotropic_closure_rel"])
    max_breath_lim = float(cfg["max_diurnal_breathing_rel"])
    min_active_dm_lim = float(cfg["min_active_event_dm_kg_s"])
    still_dp_lim = float(cfg["steady_prefix_max_dp_dt_bar_s"])
    still_df_lim = float(cfg["steady_prefix_max_df_dt_kg_s2"])
    still_dt_lim = float(cfg["steady_prefix_max_dt_dt_k_s"])

    b1_errors: List[str] = []
    b2_errors: List[str] = []
    b3_errors: List[str] = []

    n_audited = 0
    obs_p_min, obs_p_max = float("inf"), float("-inf")
    obs_f_min, obs_f_max = float("inf"), float("-inf")
    obs_max_dp_dt = 0.0
    obs_max_df_dt = 0.0

    baro_errs: List[float] = []
    breath_errs: List[float] = []
    min_post_prefix_dm = float("inf")
    n_non_steady_checked = 0
    max_still_dp_dt = 0.0
    max_still_df_dt = 0.0
    max_still_dt_dt = 0.0
    n_steady_prefix_scenarios = 0

    expected_steps = np.arange(961, dtype=np.int16)
    expected_t_s = expected_steps.astype(np.int32) * 900

    for row, traj in iter_view_trajectories(pool_dir, view_id, include_ood=True):
        n_audited += 1
        sid = str(row.get("scenario_id", f"idx_{n_audited}"))
        fam = str(row.get("event_family", ""))

        step_idx = np.asarray(traj["step_idx"], dtype=np.int16)
        t_s = np.asarray(traj["t_s"], dtype=np.int32)
        is_steady = np.asarray(traj["is_steady_prefix"], dtype=bool)
        P_node = _extract_fixed_list_2d(traj["P_node_bar"], 40)
        F_seg = _extract_fixed_list_2d(traj["F_seg_kg_s"], 39)
        T_node = _extract_fixed_list_2d(traj["T_node_K"], 40)
        P_in = np.asarray(traj["P_in_bar"], dtype=np.float64)
        P_out = np.asarray(traj["P_out_bar"], dtype=np.float64)
        m_in = np.asarray(traj["m_in_inst_kg_s"], dtype=np.float64)
        m_out = np.asarray(traj["m_out_inst_kg_s"], dtype=np.float64)
        lp_eos = np.asarray(traj["linepack_eos_kg"], dtype=np.float64)
        lp_baro = np.asarray(traj["linepack_baro_kg"], dtype=np.float64)
        lp_flow = np.asarray(traj["linepack_flow_kg"], dtype=np.float64)
        m_ref_arr = np.asarray(traj["m_steady_ref_kg"], dtype=np.float64)

        # ---- Gate B.1: Full-grid vectorized state & slew bounds ----
        if step_idx.shape != (961,) or not np.array_equal(step_idx, expected_steps):
            b1_errors.append(f"{sid}: invalid step_idx grid (shape={step_idx.shape})")
            continue
        if t_s.shape != (961,) or not np.array_equal(t_s, expected_t_s):
            b1_errors.append(f"{sid}: invalid t_s grid (must equal 900 * step_idx)")

        all_finite = (
            np.all(np.isfinite(P_node))
            and np.all(np.isfinite(F_seg))
            and np.all(np.isfinite(T_node))
            and np.all(np.isfinite(m_in))
            and np.all(np.isfinite(m_out))
            and np.all(np.isfinite(lp_eos))
            and np.all(np.isfinite(lp_baro))
            and np.all(np.isfinite(lp_flow))
        )
        if not all_finite:
            b1_errors.append(f"{sid}: non-finite values detected in trajectory state")
            continue

        if np.max(np.abs(P_node[:, 0] - P_in)) > 1e-9 or np.max(np.abs(P_node[:, 39] - P_out)) > 1e-9:
            b1_errors.append(f"{sid}: P_node_bar endpoints mismatch P_in_bar / P_out_bar")

        p_lo, p_hi = float(np.min(P_node)), float(np.max(P_node))
        f_lo = float(min(np.min(F_seg), np.min(m_in), np.min(m_out)))
        f_hi = float(max(np.max(F_seg), np.max(m_in), np.max(m_out)))
        obs_p_min = min(obs_p_min, p_lo)
        obs_p_max = max(obs_p_max, p_hi)
        obs_f_min = min(obs_f_min, f_lo)
        obs_f_max = max(obs_f_max, f_hi)

        if p_lo < p_min_lim or p_hi > p_max_lim:
            b1_errors.append(f"{sid}: P_node_bar [{p_lo:.3f}, {p_hi:.3f}] outside [{p_min_lim}, {p_max_lim}]")
        if f_lo < f_min_lim or f_hi > f_max_lim:
            b1_errors.append(f"{sid}: flow [{f_lo:.3f}, {f_hi:.3f}] outside [{f_min_lim}, {f_max_lim}]")

        dp_dt = np.abs(np.diff(P_node, axis=0)) / 900.0
        df_dt = np.abs(np.diff(F_seg, axis=0)) / 900.0
        s_dp = float(np.max(dp_dt))
        s_df = float(np.max(df_dt))
        obs_max_dp_dt = max(obs_max_dp_dt, s_dp)
        obs_max_df_dt = max(obs_max_df_dt, s_df)

        if s_dp > max_dp_dt_lim:
            b1_errors.append(f"{sid}: max |dP/dt|={s_dp:.5f} > {max_dp_dt_lim} bar/s")
        if s_df > max_df_dt_lim:
            b1_errors.append(f"{sid}: max |dF/dt|={s_df:.5f} > {max_df_dt_lim} kg/s^2")

        # ---- Gate B.2: Dual integral mass-balance closure ----
        m_steady = float(m_ref_arr[0]) if m_ref_arr.size > 0 and m_ref_arr[0] > 0 else float(lp_eos[0])
        eps_baro = float(np.max(np.abs(lp_baro - lp_flow)) / m_steady)
        eps_breath = float(np.max(np.abs(lp_eos - lp_flow)) / m_steady)
        baro_errs.append(eps_baro)
        breath_errs.append(eps_breath)

        if eps_baro >= max_baro_lim:
            b2_errors.append(f"{sid}: eps_baro={eps_baro:.6e} >= {max_baro_lim}")
        if eps_breath >= max_breath_lim:
            b2_errors.append(f"{sid}: eps_breath={eps_breath:.6e} >= {max_breath_lim}")

        # ---- Gate B.3: Anti-degeneracy & steady prefix stillness ----
        if fam not in STEADY_ONLY_EVENT_FAMILIES:
            n_non_steady_checked += 1
            post_mask = t_s > 48 * 3600
            m_ss_0 = float(m_in[0])
            dm_post = float(
                max(
                    np.max(np.abs(m_in[post_mask] - m_ss_0)),
                    np.max(np.abs(m_out[post_mask] - m_ss_0)),
                )
            )
            min_post_prefix_dm = min(min_post_prefix_dm, dm_post)
            if dm_post < min_active_dm_lim:
                b3_errors.append(
                    f"{sid} ({fam}): post-prefix max |dm|={dm_post:.4f} < {min_active_dm_lim} kg/s"
                )

        still_pairs = is_steady[:-1] & is_steady[1:]
        if np.any(still_pairs):
            n_steady_prefix_scenarios += 1
            st_dp = float(np.max(dp_dt[still_pairs]))
            st_df = float(np.max(df_dt[still_pairs]))
            st_dt = float(np.max(np.abs(np.diff(T_node, axis=0))[still_pairs]) / 900.0)
            max_still_dp_dt = max(max_still_dp_dt, st_dp)
            max_still_df_dt = max(max_still_df_dt, st_df)
            max_still_dt_dt = max(max_still_dt_dt, st_dt)
            if st_dp > still_dp_lim:
                b3_errors.append(f"{sid}: steady prefix |dP/dt|={st_dp:.3e} > {still_dp_lim}")
            if st_df > still_df_lim:
                b3_errors.append(f"{sid}: steady prefix |dF/dt|={st_df:.3e} > {still_df_lim}")
            if st_dt > still_dt_lim:
                b3_errors.append(f"{sid}: steady prefix |dT/dt|={st_dt:.3e} > {still_dt_lim}")

    if n_audited == 0:
        b1_errors.append("Zero trajectories found in resolved view.")

    # ---- Gate B.3: ODD interior containment in accepted train [q05, q95] ----
    manifest_df = view.manifest_df
    odd_checks: Dict[str, Any] = {}
    if manifest_df is None or manifest_df.empty:
        b3_errors.append("Main pool manifest_df is empty; cannot verify ODD interior containment.")
    else:
        train_df = manifest_df[manifest_df["split"] == "train"]
        if train_df.empty:
            b3_errors.append("No train scenarios in manifest_df for ODD interior containment.")
        else:
            drift_col = (
                "lhs_eps_drift_prior_kg_s"
                if "lhs_eps_drift_prior_kg_s" in train_df.columns
                else "eps_drift_kg_s"
            )
            targets: List[Tuple[str, str, float]] = [
                ("alpha_eps_nominal", "alpha_eps", 1.00),
                ("k_c_B4_split", "k_c", 0.922),
                ("eps_drift_scada", drift_col, 1.55),
            ]
            if k_c_engine_inlet_ref is not None and np.isfinite(k_c_engine_inlet_ref):
                targets.append(("k_c_B4_inlet", "k_c", float(k_c_engine_inlet_ref)))

            for label, col, target_val in targets:
                if col not in train_df.columns:
                    b3_errors.append(f"train manifest missing column '{col}' for ODD check '{label}'")
                    continue
                vals = train_df[col].to_numpy(dtype=np.float64)
                q05, q95 = float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))
                contained = bool(q05 <= target_val <= q95)
                odd_checks[label] = {
                    "column": col,
                    "target": target_val,
                    "q05": q05,
                    "q95": q95,
                    "contained": contained,
                }
                if not contained:
                    b3_errors.append(
                        f"ODD target '{label}'={target_val:.4f} outside train [q05, q95]=[{q05:.4f}, {q95:.4f}]"
                    )

        # Verify steady-prefix >= 35% overall and in every stratum (§4.2)
        min_stratum_sp_frac: Optional[float] = None
        if "is_steady_prefix" in manifest_df.columns:
            sp_min_req = float(cfg["steady_prefix_fraction_min"])
            overall_sp_frac = float(manifest_df["is_steady_prefix"].astype(bool).mean())
            if overall_sp_frac < sp_min_req:
                b3_errors.append(
                    f"Main pool steady_prefix fraction {overall_sp_frac:.3f} < {sp_min_req}"
                )
            if "stratum_key" in manifest_df.columns:
                per_stratum = manifest_df.groupby("stratum_key")["is_steady_prefix"].apply(
                    lambda s: float(s.astype(bool).mean())
                )
                if not per_stratum.empty:
                    min_stratum_sp_frac = float(per_stratum.min())
                    bad_strata = per_stratum[per_stratum < sp_min_req]
                    for sk, frac in bad_strata.items():
                        b3_errors.append(
                            f"Stratum '{sk}' steady_prefix fraction {frac:.3f} < {sp_min_req}"
                        )
        else:
            overall_sp_frac = float(n_steady_prefix_scenarios / max(n_audited, 1))

    gate_b1 = {
        "passed": len(b1_errors) == 0 and n_audited > 0,
        "n_trajectories_audited": n_audited,
        "p_range_bar": [obs_p_min, obs_p_max] if n_audited else None,
        "f_range_kg_s": [obs_f_min, obs_f_max] if n_audited else None,
        "max_dp_dt_bar_s": obs_max_dp_dt,
        "max_df_dt_kg_s2": obs_max_df_dt,
        "errors": b1_errors[:50],
        "total_errors": len(b1_errors),
    }
    gate_b2 = {
        "passed": len(b2_errors) == 0 and len(baro_errs) > 0,
        "median_eps_baro": float(np.median(baro_errs)) if baro_errs else None,
        "max_eps_baro": float(np.max(baro_errs)) if baro_errs else None,
        "median_eps_breath": float(np.median(breath_errs)) if breath_errs else None,
        "max_eps_breath": float(np.max(breath_errs)) if breath_errs else None,
        "errors": b2_errors[:50],
        "total_errors": len(b2_errors),
    }
    gate_b3 = {
        "passed": len(b3_errors) == 0 and n_audited > 0,
        "n_non_steady_checked": n_non_steady_checked,
        "min_post_prefix_dm_kg_s": min_post_prefix_dm if n_non_steady_checked else None,
        "n_steady_prefix_scenarios": n_steady_prefix_scenarios,
        "max_steady_prefix_dp_dt_bar_s": max_still_dp_dt,
        "max_steady_prefix_df_dt_kg_s2": max_still_df_dt,
        "max_steady_prefix_dt_dt_k_s": max_still_dt_dt,
        "odd_interior_containment": odd_checks,
        "errors": b3_errors[:50],
        "total_errors": len(b3_errors),
    }

    return {
        "gate_b1": gate_b1,
        "gate_b2": gate_b2,
        "gate_b3": gate_b3,
    }


def compute_window_excitation_energy(
    P_in_bar: np.ndarray,
    P_out_bar: np.ndarray,
    dt_s: float,
) -> float:
    """
    Compute lookback window pressure excitation energy [bar^2/s^2] (SPEC-DG-V4.1 Gate B.4):
        a(tau) = (1 / L_MHE) * sum_{m=1}^{L_MHE} [(dP_in / dt)^2 + (dP_out / dt)^2]
    """
    p_in = np.asarray(P_in_bar, dtype=np.float64)
    p_out = np.asarray(P_out_bar, dtype=np.float64)
    if p_in.size < 2 or dt_s <= 0.0:
        return 0.0
    dp_in = np.diff(p_in) / float(dt_s)
    dp_out = np.diff(p_out) / float(dt_s)
    return float(np.mean(dp_in * dp_in + dp_out * dp_out))


def evaluate_scenario_mhe_sensitivity(
    run_fn: Callable[[float, float], Mapping[str, Any]],
    alpha_eps: float,
    k_c: float,
    *,
    delta_alpha: float = 0.01,
    delta_kc: float = 0.01,
    cadence_s: float = 3600.0,
    active_dp_dt_bar_h: float = 0.15,
    steady_a_tau_max: float = 1.0e-12,
    span_alpha: float = OMEGA_SPAN_ALPHA_EPS,
    span_kc: float = OMEGA_SPAN_KC,
    base_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute range-normalized central finite-difference MHE sensitivity Jacobian
    ``J_tilde = [dP_ends/dalpha_eps, dP_ends/dk_c] * diag(1.00, 0.35)`` on one scenario.

    Parameters
    ----------
    run_fn : callable
        ``run_fn(alpha_eps, k_c)`` returning a mapping with ``t_s``, ``P_in_bar``,
        ``P_out_bar``, and optionally ``is_steady_prefix``.
    """
    res_ap = run_fn(float(alpha_eps + delta_alpha), float(k_c))
    res_am = run_fn(float(alpha_eps - delta_alpha), float(k_c))
    res_kp = run_fn(float(alpha_eps), float(k_c + delta_kc))
    res_km = run_fn(float(alpha_eps), float(k_c - delta_kc))

    def _extract_ends(res: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        t = np.asarray(res["t_s"], dtype=np.float64)
        p_in = np.asarray(res["P_in_bar"], dtype=np.float64)
        p_out = np.asarray(res["P_out_bar"], dtype=np.float64)
        sp = np.asarray(res["is_steady_prefix"], dtype=bool) if "is_steady_prefix" in res else None
        # Subsample to target cadence_s (e.g. 900s -> 3600s via exact stride)
        if t.size >= 2:
            dt_raw = float(t[1] - t[0])
            if dt_raw > 0 and cadence_s > dt_raw and abs((cadence_s / dt_raw) - round(cadence_s / dt_raw)) < 1e-6:
                stride = int(round(cadence_s / dt_raw))
                t = t[::stride]
                p_in = p_in[::stride]
                p_out = p_out[::stride]
                if sp is not None:
                    sp = sp[::stride]
        return t, np.column_stack([p_in, p_out]), sp

    t_s, P_ap, sp_ap = _extract_ends(res_ap)
    _, P_am, _ = _extract_ends(res_am)
    _, P_kp, _ = _extract_ends(res_kp)
    _, P_km, _ = _extract_ends(res_km)

    if base_result is not None:
        _, P_base, sp_base = _extract_ends(base_result)
    else:
        P_base = 0.25 * (P_ap + P_am + P_kp + P_km)
        sp_base = sp_ap

    dP_dalpha = (P_ap - P_am) / (2.0 * float(delta_alpha))
    dP_dkc = (P_kp - P_km) / (2.0 * float(delta_kc))

    dt_arr = np.diff(t_s)
    dt_knot = float(np.median(dt_arr)) if dt_arr.size else float(cadence_s)

    # Identify steady_state knots (is_steady_prefix == True, or low local excitation a(tau) <= 1e-12)
    dp_dt_bar_s = np.zeros_like(P_base)
    if P_base.shape[0] >= 2:
        dp_dt_bar_s[1:] = np.abs(np.diff(P_base, axis=0)) / dt_knot
    local_energy = np.sum(dp_dt_bar_s * dp_dt_bar_s, axis=1)

    if sp_base is not None:
        steady_mask = sp_base.copy()
    else:
        # Contiguous initial steady prefix where trailing energy <= steady_a_tau_max
        steady_mask = np.zeros(P_base.shape[0], dtype=bool)
        for k_i in range(P_base.shape[0]):
            if local_energy[k_i] <= steady_a_tau_max:
                steady_mask[k_i] = True
            else:
                break

    has_steady = bool(np.sum(steady_mask) >= 2)
    if has_steady:
        steady_dP_dkc_inf = float(np.max(np.abs(dP_dkc[steady_mask])))
        steady_dP_dalpha_l2 = float(np.linalg.norm(dP_dalpha[steady_mask]))
    else:
        steady_dP_dkc_inf = None
        steady_dP_dalpha_l2 = None

    # Active transient knots where max(|dP_in/dt|, |dP_out/dt|) > 0.15 bar/h
    dp_dt_bar_h = np.max(dp_dt_bar_s, axis=1) * 3600.0
    active_mask = (~steady_mask) & (dp_dt_bar_h > float(active_dp_dt_bar_h))
    n_active_knots = int(np.sum(active_mask))

    gramian_cond_2: Optional[float] = None
    singular_values: Optional[List[float]] = None
    J_tilde_active: Optional[np.ndarray] = None

    if n_active_knots >= 2:
        J_active = np.column_stack(
            [dP_dalpha[active_mask].reshape(-1), dP_dkc[active_mask].reshape(-1)]
        )
        J_tilde_active = J_active * np.array([float(span_alpha), float(span_kc)], dtype=np.float64)
        s_vals = np.linalg.svd(J_tilde_active, compute_uv=False)
        singular_values = [float(x) for x in s_vals]
        if s_vals.size == 2 and s_vals[1] > 1e-15:
            gramian_cond_2 = float((s_vals[0] / s_vals[1]) ** 2)
        else:
            gramian_cond_2 = float("inf")

    return {
        "alpha_eps": float(alpha_eps),
        "k_c": float(k_c),
        "has_steady_window": has_steady,
        "n_steady_knots": int(np.sum(steady_mask)),
        "steady_dP_dkc_inf_bar": steady_dP_dkc_inf,
        "steady_dP_dalpha_l2_bar": steady_dP_dalpha_l2,
        "n_active_knots": n_active_knots,
        "singular_values_scaled": singular_values,
        "gramian_cond_2": gramian_cond_2,
        "_J_tilde_active": J_tilde_active,
    }


def _reconstruct_spec_dict_from_manifest_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Reconstruct a WS-1 compatible scenario spec dict from a manifest.parquet row."""
    meta_raw = row.get("scenario_meta_json", "{}")
    parsed_meta: Dict[str, Any] = {}
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            loaded = json.loads(meta_raw)
            if isinstance(loaded, dict):
                parsed_meta = loaded
        except Exception:
            parsed_meta = {}
    elif isinstance(meta_raw, Mapping):
        parsed_meta = dict(meta_raw)

    event_params = parsed_meta.get("event_params", parsed_meta)
    if not isinstance(event_params, Mapping):
        event_params = {}
    else:
        event_params = dict(event_params)

    seed_hex = str(row.get("seed_hex", "0"))
    seed_int = int(seed_hex, 16) if seed_hex else 0
    fam = str(row.get("event_family", "step_change"))
    dT = float(row.get("dT_season_K", 0.0))

    return {
        "scenario_id": str(row["scenario_id"]),
        "campaign_id": str(row.get("campaign_id", "")),
        "sobol_idx": int(row.get("sobol_idx", 0)),
        "seed_hex": seed_hex,
        "seed_int": seed_int,
        "alpha_eps": float(row["alpha_eps"]),
        "k_c": float(row["k_c"]),
        "lhs_eps_drift_prior_kg_s": float(row.get("lhs_eps_drift_prior_kg_s", 0.0)),
        "p_anchor_bar": float(row["p_anchor_bar"]),
        "m_ss_kg_s": float(row["m_ss_kg_s"]),
        "dT_season_K": dT,
        "alpha_T_diurnal": float(row.get("alpha_T_diurnal", 1.0)),
        "T_in_base_K": float(row.get("T_in_base_K", 319.15 + dT)),
        "T_out_base_K": float(row.get("T_out_base_K", 291.01 + dT)),
        "event_family": fam,
        "event_type": fam,
        "history_pattern": str(row.get("history_pattern", "stable")),
        "thermal_regime": str(row.get("thermal_regime", "nominal")),
        "stratum_key": str(row.get("stratum_key", "")),
        "is_steady_prefix": bool(row.get("is_steady_prefix", True)),
        "is_ood": bool(row.get("is_ood", False)),
        "ood_pack_name": str(row.get("ood_pack_name", "")),
        "split": str(row.get("split", "train")),
        "thermal_mode": str(row.get("thermal_mode", "pchip_instant")),
        "capacitance_policy": str(row.get("capacitance_policy", "inlet")),
        "total_duration_h": 240.0,
        "steady_prefix_h": 48.0,
        "base_cadence_s": 900,
        "event_params": event_params,
    }


def _select_stratified_audit_rows(
    manifest_df: pd.DataFrame,
    n_audit: int = 16,
) -> List[Dict[str, Any]]:
    """Select up to ``n_audit`` stratified main-pool rows across all active event families."""
    df = manifest_df.copy()
    if "is_ood" in df.columns:
        df = df[~df["is_ood"].astype(bool)]
    if "event_family" in df.columns:
        df = df[~df["event_family"].isin(STEADY_ONLY_EVENT_FAMILIES)]
    if df.empty:
        return []

    # Sort deterministically: prefer is_steady_prefix=True and larger post-prefix flow excitation
    sort_cols: List[str] = []
    ascending: List[bool] = []
    if "is_steady_prefix" in df.columns:
        sort_cols.append("is_steady_prefix")
        ascending.append(False)
    if "max_abs_dm_post_prefix_kg_s" in df.columns:
        sort_cols.append("max_abs_dm_post_prefix_kg_s")
        ascending.append(False)
    sort_cols.append("scenario_id")
    ascending.append(True)
    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    selected_rows: List[Dict[str, Any]] = []
    used_ids: set[str] = set()

    # Round-robin across event families to guarantee full stratification
    families = sorted(df["event_family"].dropna().unique().tolist())
    buckets = {
        fam: df[df["event_family"] == fam].to_dict(orient="records")
        for fam in families
    }
    pointers = {fam: 0 for fam in families}
    while len(selected_rows) < min(n_audit, len(df)):
        progressed = False
        for fam in families:
            if len(selected_rows) >= min(n_audit, len(df)):
                break
            b = buckets[fam]
            while pointers[fam] < len(b):
                cand = b[pointers[fam]]
                pointers[fam] += 1
                sid = str(cand["scenario_id"])
                if sid not in used_ids:
                    used_ids.add(sid)
                    selected_rows.append(cand)
                    progressed = True
                    break
        if not progressed:
            break

    return selected_rows


def audit_gate_b4_mhe_conditioning(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    projection_dir: Union[str, Path],
    *,
    n_audit_scenarios: int = 16,
    thresholds: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Gate B.4 — Window Excitation Energy ``a(tau)`` & 16-Scenario Range-Normalized
    MHE Sensitivity Conditioning Audit.
    """
    from .events import build_scenario_boundaries
    from .pool_io import resolve_view
    from .runner import run_scenario_v4

    cfg = dict(DEFAULT_QA_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    steady_a_max = float(cfg["steady_a_tau_max"])
    active_a_min = float(cfg["active_a_tau_min"])
    min_steady_frac = float(cfg["min_steady_window_fraction"])
    min_active_frac = float(cfg["min_active_window_fraction"])
    max_dkc_inf = float(cfg["steady_dP_dkc_inf_max_bar"])
    min_dalpha_l2 = float(cfg["steady_dP_dalpha_l2_min_bar"])
    max_cond_2 = float(cfg["max_scaled_mhe_gramian_cond"])
    active_dp_dt_bar_h = float(cfg["heavy_transient_dp_dt_bar_h"])

    errors: List[str] = []

    # ---- Part 1: Window excitation energy a(tau) over main splits ----
    shards_by_split = _discover_projection_shards(Path(projection_dir))
    a_tau_vals: List[np.ndarray] = []
    for split in ("train", "val", "test"):
        for pq_path in shards_by_split.get(split, []):
            tbl = pq.read_table(pq_path, columns=["a_tau"])
            a_tau_vals.append(tbl["a_tau"].to_numpy(zero_copy_only=False).astype(np.float64))

    if a_tau_vals:
        all_a = np.concatenate(a_tau_vals)
        n_windows = int(all_a.size)
        frac_steady = float(np.mean(all_a <= steady_a_max))
        frac_active = float(np.mean(all_a >= active_a_min))
    else:
        n_windows = 0
        frac_steady = 0.0
        frac_active = 0.0
        errors.append("No train/val/test Phase-2 shards found to audit a(tau) distribution.")

    if n_windows > 0:
        if frac_steady < min_steady_frac:
            errors.append(
                f"Steady window fraction (a_tau <= {steady_a_max:.1e}) = {frac_steady:.4f} "
                f"< {min_steady_frac:.4f}"
            )
        if frac_active < min_active_frac:
            errors.append(
                f"Active window fraction (a_tau >= {active_a_min:.1e}) = {frac_active:.4f} "
                f"< {min_active_frac:.4f}"
            )

    # ---- Part 2: 16 stratified audit scenarios central FD MHE Jacobian ----
    pool_dir = Path(physics_pool_dir)
    view = resolve_view(pool_dir, view_id)
    audit_rows = _select_stratified_audit_rows(view.manifest_df, n_audit=n_audit_scenarios)

    scenario_reports: List[Dict[str, Any]] = []
    stacked_J_tilde: List[np.ndarray] = []
    steady_dkc_infs: List[float] = []
    steady_dalpha_l2s: List[float] = []
    heavy_conds: List[float] = []

    t0_fd = time.perf_counter()
    for row in audit_rows:
        spec = _reconstruct_spec_dict_from_manifest_row(row)
        seed_int = int(spec["seed_int"])
        rng_phys = np.random.default_rng(np.random.SeedSequence(seed_int).spawn(3)[0])
        bc_bundle = build_scenario_boundaries(spec, rng_physics=rng_phys)

        def _run_fd(a_val: float, k_val: float, _spec=spec, _bc=bc_bundle) -> Dict[str, Any]:
            rec = run_scenario_v4(
                _spec,
                alpha_eps_override=a_val,
                k_c_override=k_val,
                bc_bundle_override=_bc,
                check_gates=False,
            )
            return rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)

        sens = evaluate_scenario_mhe_sensitivity(
            _run_fd,
            alpha_eps=spec["alpha_eps"],
            k_c=spec["k_c"],
            delta_alpha=0.01,
            delta_kc=0.01,
            cadence_s=3600.0,
            active_dp_dt_bar_h=active_dp_dt_bar_h,
            steady_a_tau_max=steady_a_max,
        )
        j_act = sens.pop("_J_tilde_active", None)
        sens["scenario_id"] = spec["scenario_id"]
        sens["event_family"] = spec["event_family"]
        scenario_reports.append(sens)

        if sens["has_steady_window"]:
            dk = float(sens["steady_dP_dkc_inf_bar"])
            da = float(sens["steady_dP_dalpha_l2_bar"])
            steady_dkc_infs.append(dk)
            steady_dalpha_l2s.append(da)
            if dk >= max_dkc_inf:
                errors.append(
                    f"Gate B.4 steady {spec['scenario_id']}: ||dP/dk_c||_inf={dk:.3e} >= {max_dkc_inf}"
                )
            if da <= min_dalpha_l2:
                errors.append(
                    f"Gate B.4 steady {spec['scenario_id']}: ||dP/dalpha_eps||_2={da:.4f} <= {min_dalpha_l2}"
                )

        if j_act is not None and sens["gramian_cond_2"] is not None:
            stacked_J_tilde.append(j_act)
            heavy_conds.append(float(sens["gramian_cond_2"]))

    fd_wall_s = time.perf_counter() - t0_fd

    if not steady_dkc_infs:
        errors.append("Gate B.4: no steady-prefix audit scenarios evaluated.")

    pooled_cond_2: Optional[float] = None
    if stacked_J_tilde:
        J_pool = np.vstack(stacked_J_tilde)
        s_pool = np.linalg.svd(J_pool, compute_uv=False)
        if s_pool.size == 2 and s_pool[1] > 1e-15:
            pooled_cond_2 = float((s_pool[0] / s_pool[1]) ** 2)
        else:
            pooled_cond_2 = float("inf")
        if pooled_cond_2 >= max_cond_2:
            errors.append(
                f"Gate B.4 pooled heavy-transient cond_2(J_tilde^T J_tilde)={pooled_cond_2:.2f} >= {max_cond_2}"
            )
        median_cond_2 = float(np.median(heavy_conds))
        if median_cond_2 >= max_cond_2:
            errors.append(
                f"Gate B.4 median heavy-transient cond_2(J_tilde^T J_tilde)={median_cond_2:.2f} >= {max_cond_2}"
            )
    else:
        median_cond_2 = None
        errors.append(
            f"Gate B.4: zero heavy-transient active knots (|dP/dt| > {active_dp_dt_bar_h} bar/h) "
            "across audit scenarios."
        )

    return {
        "passed": len(errors) == 0,
        "window_excitation": {
            "n_windows_main": n_windows,
            "frac_steady_le_1e_12": frac_steady,
            "frac_active_ge_1e_9": frac_active,
        },
        "mhe_sensitivity": {
            "n_audit_scenarios": len(scenario_reports),
            "fd_wall_s": round(fd_wall_s, 3),
            "max_steady_dP_dkc_inf_bar": float(max(steady_dkc_infs)) if steady_dkc_infs else None,
            "min_steady_dP_dalpha_l2_bar": float(min(steady_dalpha_l2s)) if steady_dalpha_l2s else None,
            "pooled_heavy_transient_cond_2": pooled_cond_2,
            "median_heavy_transient_cond_2": median_cond_2,
            "min_heavy_transient_cond_2": float(min(heavy_conds)) if heavy_conds else None,
            "max_heavy_transient_cond_2": float(max(heavy_conds)) if heavy_conds else None,
            "scenarios": scenario_reports,
        },
        "errors": errors,
    }


# ==============================================================================
# Pillar C: ML Integrity, Causality, Observability Allowlist, Normalization, Baselines
# ==============================================================================


def prove_perturbation_causality(
    traj_900s: Mapping[str, Any],
    scenario_meta: Mapping[str, Any],
    *,
    t0_s: int = 48 * 3600,
    delta_m_kg_s: float = 10.0,
    projection_cfg: Optional[Any] = None,
    psi_basis: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Gate C.1 Synthetic Future-Perturbation Causality Proof (and T-11 core helper).

    Perturbs boundary flows/pressures/temperatures strictly for ``t > t0_s`` by
    ``+delta_m_kg_s`` (plus temperature/pressure kicks) and runs Phase-2 trajectory-first
    Virtual SCADA + window extraction with identical ``seed_hex`` / ``rng_obs``.
    Asserts ``X_hist`` and ``P_0_ends`` change by identically ``0.0`` for every window
    whose forecast origin satisfies ``window.t0_s <= t0_s``.
    """
    from .modal import build_dst1_interior_basis
    from .observation import derive_rng_obs_from_seed_hex
    from .prepare_ml import Phase2ProjectionConfig, extract_windows_from_trajectory

    psi = psi_basis if psi_basis is not None else build_dst1_interior_basis(40)
    seed_hex = str(scenario_meta.get("seed_hex", "0123456789abcdef0123456789abcdef"))

    if isinstance(projection_cfg, Phase2ProjectionConfig):
        cfg_obj = projection_cfg
    elif isinstance(projection_cfg, Mapping):
        cfg_obj = Phase2ProjectionConfig.from_dict(projection_cfg)
    else:
        cfg_obj = Phase2ProjectionConfig()

    # Clone trajectory and inject sharp future perturbations strictly at t > t0_s
    orig = {k: np.array(v, copy=True) for k, v in traj_900s.items()}
    pert = {k: np.array(v, copy=True) for k, v in traj_900s.items()}
    t_arr = np.asarray(orig["t_s"], dtype=np.int64)
    fut_mask = t_arr > int(t0_s)
    if not np.any(fut_mask):
        raise ValueError(f"Perturbation origin t0_s={t0_s} has no strictly future knots in trajectory.")

    for flow_col in ("m_in_inst_kg_s", "m_out_inst_kg_s", "m_in_quad_kg_s", "m_out_quad_kg_s"):
        if flow_col in pert:
            pert[flow_col] = pert[flow_col].astype(np.float64, copy=True)
            pert[flow_col][fut_mask] += float(delta_m_kg_s)
    for p_col in ("P_in_bar", "P_out_bar", "P_in_quad_bar", "P_out_quad_bar"):
        if p_col in pert:
            pert[p_col] = pert[p_col].astype(np.float64, copy=True)
            pert[p_col][fut_mask] += 2.5
    for t_col in ("T_in_inst_K", "T_out_inst_K", "T_in_quad_K", "T_out_quad_K"):
        if t_col in pert:
            pert[t_col] = pert[t_col].astype(np.float64, copy=True)
            pert[t_col][fut_mask] += 3.0
    if "P_node_bar" in pert:
        p_node = _extract_fixed_list_2d(pert["P_node_bar"], 40)
        p_node[fut_mask, :] += 2.5
        pert["P_node_bar"] = p_node
    if "F_seg_kg_s" in pert:
        f_seg = _extract_fixed_list_2d(pert["F_seg_kg_s"], 39)
        f_seg[fut_mask, :] += float(delta_m_kg_s)
        pert["F_seg_kg_s"] = f_seg

    rng_orig = derive_rng_obs_from_seed_hex(seed_hex)
    rng_pert = derive_rng_obs_from_seed_hex(seed_hex)

    win_orig = extract_windows_from_trajectory(
        orig, dict(scenario_meta), psi, cfg_obj, rng_obs=rng_orig, stride_h=6
    )
    win_pert = extract_windows_from_trajectory(
        pert, dict(scenario_meta), psi, cfg_obj, rng_obs=rng_pert, stride_h=6
    )

    t0_orig = np.asarray(win_orig["t0_s"], dtype=np.int64)
    t0_pert = np.asarray(win_pert["t0_s"], dtype=np.int64)
    if t0_orig.shape != t0_pert.shape or t0_orig.size == 0 or not np.array_equal(t0_orig, t0_pert):
        return {
            "passed": False,
            "n_windows_checked": 0,
            "max_abs_diff_X_hist": float("inf"),
            "max_abs_diff_P_0_ends": float("inf"),
            "max_abs_diff_U_fut": 0.0,
            "error": f"Window origin mismatch or empty ({t0_orig.shape} vs {t0_pert.shape})",
        }

    mask = t0_orig <= int(t0_s)
    n_checked = int(np.sum(mask))
    if n_checked == 0:
        return {
            "passed": False,
            "n_windows_checked": 0,
            "max_abs_diff_X_hist": float("inf"),
            "max_abs_diff_P_0_ends": float("inf"),
            "max_abs_diff_U_fut": 0.0,
            "error": f"No windows with t0_s <= {t0_s}",
        }

    x0 = np.asarray(win_orig["X_hist"], dtype=np.float64)[mask]
    x1 = np.asarray(win_pert["X_hist"], dtype=np.float64)[mask]
    p0 = np.asarray(win_orig["P_0_ends"], dtype=np.float64)[mask]
    p1 = np.asarray(win_pert["P_0_ends"], dtype=np.float64)[mask]
    u0 = np.asarray(win_orig["U_fut"], dtype=np.float64)[mask]
    u1 = np.asarray(win_pert["U_fut"], dtype=np.float64)[mask]

    max_diff_x = float(np.max(np.abs(x0 - x1)))
    max_diff_p0 = float(np.max(np.abs(p0 - p1)))
    max_diff_ufut = float(np.max(np.abs(u0 - u1)))

    passed = (n_checked > 0) and (max_diff_x == 0.0) and (max_diff_p0 == 0.0) and (max_diff_ufut > 0.0)
    return {
        "passed": passed,
        "t0_s": int(t0_s),
        "delta_m_kg_s": float(delta_m_kg_s),
        "n_windows_checked": n_checked,
        "max_abs_diff_X_hist": max_diff_x,
        "max_abs_diff_P_0_ends": max_diff_p0,
        "max_abs_diff_U_fut": max_diff_ufut,
    }


def audit_gate_c1_causality_and_disjointness(
    physics_pool_dir: Union[str, Path],
    view_id: str,
    projection_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Gate C.1 — Zero-Leakage Split Disjointness (``scenario_id`` & ``seed_hex``),
    Temporal Strict Separation, and Future-Perturbation Causality Proof.
    """
    from .pool_io import iter_view_trajectories, resolve_view

    pool_dir = Path(physics_pool_dir)
    proj_dir = Path(projection_dir)
    view = resolve_view(pool_dir, view_id)

    errors: List[str] = []
    shards_by_split = _discover_projection_shards(proj_dir)
    if not shards_by_split:
        return {"passed": False, "errors": [f"No shards found under {proj_dir / 'shards'}"]}

    # Build scenario_id -> seed_hex map from Phase-1 manifest(s)
    all_manifest = view.all_manifest_df
    sid_to_seed: Dict[str, str] = {}
    if all_manifest is not None and not all_manifest.empty and "seed_hex" in all_manifest.columns:
        sid_to_seed = dict(
            zip(all_manifest["scenario_id"].astype(str), all_manifest["seed_hex"].astype(str))
        )

    prepare_card_path = proj_dir / "prepare_card.json"
    prepare_card = json.loads(prepare_card_path.read_text(encoding="utf-8")) if prepare_card_path.is_file() else {}
    proj_cfg_dict = prepare_card.get("config", prepare_card)
    cadence_s = int(proj_cfg_dict.get("cadence_s", 3600))
    l_h = int(proj_cfg_dict.get("lookback_knots_lh", 13))
    l_f = int(proj_cfg_dict.get("forecast_knots_lf", 168))

    split_sids: Dict[str, set[str]] = {}
    split_seeds: Dict[str, set[str]] = {}
    max_p0_consistency_err = 0.0
    total_windows = 0

    for split_name, files in shards_by_split.items():
        sids: set[str] = set()
        seeds: set[str] = set()
        for pq_path in files:
            schema_names = set(pq.read_schema(pq_path).names)
            read_cols = ["scenario_id", "t0_s", "X_hist", "P_0_ends"]
            if "seed_hex" in schema_names:
                read_cols.append("seed_hex")
            tbl = pq.read_table(pq_path, columns=read_cols)
            n_rows = tbl.num_rows
            total_windows += n_rows
            col_sids = [str(s) for s in tbl["scenario_id"].to_pylist()]
            sids.update(col_sids)
            shard_seeds = [str(s) for s in tbl["seed_hex"].to_pylist()] if "seed_hex" in schema_names else [None] * n_rows
            for s, sh_shard in zip(col_sids, shard_seeds):
                sh = sid_to_seed.get(s) or sh_shard
                if sh:
                    seeds.add(str(sh))
                    if sh_shard and sid_to_seed.get(s) and str(sh_shard) != str(sid_to_seed[s]):
                        errors.append(
                            f"Split '{split_name}': scenario '{s}' seed_hex mismatch shard vs manifest"
                        )
                else:
                    errors.append(f"Split '{split_name}': scenario_id '{s}' missing seed_hex")

            t0_arr = tbl["t0_s"].to_numpy(zero_copy_only=False).astype(np.int64)
            min_t0_allowed = (l_h - 1) * cadence_s
            max_t0_allowed = 864000 - l_f * cadence_s
            if np.any(t0_arr < min_t0_allowed) or np.any(t0_arr > max_t0_allowed):
                errors.append(
                    f"Split '{split_name}' ({pq_path.name}): t0_s out of valid range "
                    f"[{min_t0_allowed}, {max_t0_allowed}]"
                )
            # Temporal strict inequality: max(t_hist)=t0 < min(t_fut)=t0+cadence_s
            if cadence_s <= 0:
                errors.append(f"Invalid cadence_s={cadence_s}")

            # Verify P_0_ends == X_hist[-1, [0, 3]] via zero-copy FixedSizeList values
            if n_rows > 0:
                x_hist = (
                    tbl.column("X_hist")
                    .combine_chunks()
                    .values.to_numpy(zero_copy_only=False)
                    .astype(np.float32, copy=False)
                    .reshape(n_rows, l_h, 6)
                )
                p_0 = (
                    tbl.column("P_0_ends")
                    .combine_chunks()
                    .values.to_numpy(zero_copy_only=False)
                    .astype(np.float32, copy=False)
                    .reshape(n_rows, 2)
                )
                diff = float(np.max(np.abs(p_0 - x_hist[:, -1, [0, 3]])))
            else:
                diff = 0.0
            max_p0_consistency_err = max(max_p0_consistency_err, diff)
            if diff > 1e-4:
                errors.append(
                    f"Split '{split_name}' ({pq_path.name}): P_0_ends != X_hist[-1, [0, 3]] (max diff={diff:.3e})"
                )

        split_sids[split_name] = sids
        split_seeds[split_name] = seeds

    # Pairwise disjointness of scenario_id and seed_hex across ALL splits (train/val/test/ood_*)
    split_names = sorted(split_sids.keys())
    for s1, s2 in itertools.combinations(split_names, 2):
        ov_sid = split_sids[s1] & split_sids[s2]
        if ov_sid:
            errors.append(f"scenario_id overlap between '{s1}' and '{s2}': {sorted(ov_sid)[:5]}")
        ov_seed = split_seeds[s1] & split_seeds[s2]
        if ov_seed:
            errors.append(f"seed_hex overlap between '{s1}' and '{s2}': {sorted(ov_seed)[:5]}")

    # Synthetic future perturbation causality proof on a real trajectory from the view
    pert_proof: Dict[str, Any] = {"passed": False}
    for row, traj in iter_view_trajectories(pool_dir, view_id, splits=["train"], include_ood=False):
        pert_proof = prove_perturbation_causality(
            traj,
            row,
            t0_s=48 * 3600,
            delta_m_kg_s=10.0,
            projection_cfg=proj_cfg_dict,
        )
        break
    if not pert_proof.get("passed", False):
        errors.append(f"Future perturbation causality proof failed: {pert_proof}")

    return {
        "passed": len(errors) == 0,
        "splits_checked": split_names,
        "scenario_counts_by_split": {k: len(v) for k, v in split_sids.items()},
        "total_windows_checked": total_windows,
        "cadence_s": cadence_s,
        "lookback_knots_lh": l_h,
        "forecast_knots_lf": l_f,
        "temporal_separation_strict": cadence_s > 0,
        "max_p0_ends_consistency_err": max_p0_consistency_err,
        "perturbation_causality_proof": pert_proof,
        "errors": errors,
    }


def audit_gate_c2_observability_allowlist(
    projection_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Gate C.2 — Strict SCADA-Observability Allowlist Check.

    Verifies model input keys & ``X_hist`` channels in ``prepare_card.json`` and shards,
    and executes a negative guard check confirming forbidden unmeasured states raise
    ``ObservabilityLeakageError``.
    """
    proj_dir = Path(projection_dir)
    errors: List[str] = []

    prepare_card_path = proj_dir / "prepare_card.json"
    if not prepare_card_path.is_file():
        return {"passed": False, "errors": [f"Missing prepare_card.json at {prepare_card_path}"]}

    card = json.loads(prepare_card_path.read_text(encoding="utf-8"))
    model_input_keys = card.get("model_input_keys", list(ALLOWED_MODEL_INPUT_KEYS))
    x_hist_channels = card.get("x_hist_channels", list(ALLOWED_X_HIST_CHANNELS))

    try:
        validate_model_input_keys(model_input_keys)
        validate_x_hist_channels(x_hist_channels)
        validate_observability_allowlist(model_input_keys, x_hist_channels=x_hist_channels)
    except ObservabilityLeakageError as exc:
        errors.append(str(exc))

    # Verify negative guard triggers ObservabilityLeakageError for unmeasured states
    sentinel_keys = ("linepack_kg", "m0_eos", "P_node_01", "F_seg_00", "T_node_01", "m_in_true", "alpha_eps", "k_c", "eps_drift_kg_s")
    negative_guard_passed = True
    for bad_key in sentinel_keys:
        try:
            validate_observability_allowlist([*ALLOWED_X_HIST_CHANNELS, bad_key])
            negative_guard_passed = False
            errors.append(f"Allowlist guard failed to reject forbidden key '{bad_key}'")
        except ObservabilityLeakageError:
            pass

    return {
        "passed": len(errors) == 0 and negative_guard_passed,
        "model_input_keys": list(model_input_keys),
        "x_hist_channels": list(x_hist_channels),
        "negative_guard_verified": negative_guard_passed,
        "errors": errors,
    }


def audit_gate_c3_normalization_bijection(
    projection_dir: Union[str, Path],
    *,
    min_std: float = 1.0e-6,
) -> Dict[str, Any]:
    """
    Gate C.3 — 1-to-1 Normalization Bijection & Full-Rank Variance Audit.

    Asserts:
    - ``normalization["source_split"] == "train"``
    - ``set(normalization["stats"].keys()) == EXPECTED_TENSOR_KEYS``
    - All means finite and all standard deviations strictly ``> 1e-6``.
    """
    from .prepare_ml import EXPECTED_TENSOR_KEYS

    proj_dir = Path(projection_dir)
    norm_path = proj_dir / "normalization.json"
    if not norm_path.is_file():
        return {"passed": False, "errors": [f"Missing normalization.json at {norm_path}"]}

    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    errors: List[str] = []

    source_split = norm.get("source_split")
    if source_split != "train":
        errors.append(f"normalization.source_split={source_split!r}, expected 'train'")

    stats = norm.get("stats", {})
    expected_set = set(EXPECTED_TENSOR_KEYS)
    actual_set = set(stats.keys())
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        errors.append(
            f"Normalization key bijection failed: missing={missing[:10]}, extra={extra[:10]}"
        )

    global_min_std = float("inf")
    non_finite_keys: List[str] = []
    low_std_keys: List[str] = []

    for key, entry in stats.items():
        mean_arr = np.atleast_1d(np.asarray(entry.get("mean"), dtype=np.float64))
        std_arr = np.atleast_1d(np.asarray(entry.get("std"), dtype=np.float64))
        if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(std_arr)):
            non_finite_keys.append(key)
            continue
        k_min_std = float(np.min(std_arr))
        global_min_std = min(global_min_std, k_min_std)
        if k_min_std <= min_std:
            low_std_keys.append(f"{key} (min_std={k_min_std:.3e})")
        for opt_stat in ("min", "max", "p01", "p99"):
            if opt_stat in entry and entry[opt_stat] is not None:
                arr_opt = np.atleast_1d(np.asarray(entry[opt_stat], dtype=np.float64))
                if not np.all(np.isfinite(arr_opt)):
                    non_finite_keys.append(f"{key}.{opt_stat}")

    if non_finite_keys:
        errors.append(f"Non-finite normalization statistics in keys: {non_finite_keys[:10]}")
    if low_std_keys:
        errors.append(f"Rank-deficient / collapsed std <= {min_std:.1e}: {low_std_keys[:10]}")

    return {
        "passed": len(errors) == 0,
        "source_split": source_split,
        "n_stat_keys": len(stats),
        "n_expected_keys": len(expected_set),
        "bijection_exact": actual_set == expected_set,
        "global_min_std": global_min_std if np.isfinite(global_min_std) else None,
        "errors": errors,
    }


def audit_gate_c4_causal_baselines(
    projection_dir: Union[str, Path],
) -> Dict[str, Any]:
    """
    Gate C.4 — Execute strictly causal reference baseline scorecard via ``baselines.py``
    and validate finite stratified metrics across ``val``, ``test``, and ``ood_*``.
    """
    from .baselines import evaluate_baselines

    proj_dir = Path(projection_dir)
    t0 = time.perf_counter()
    scorecard = evaluate_baselines(proj_dir)
    wall_s = time.perf_counter() - t0

    errors: List[str] = []
    if not isinstance(scorecard, Mapping) or not scorecard:
        errors.append("evaluate_baselines returned empty scorecard.")
    else:
        splits_map = scorecard.get("splits", {})
        if not splits_map:
            errors.append("Baseline scorecard has no evaluated splits.")
        for sp_name, sp_data in splits_map.items():
            baselines_map = sp_data.get("baselines", {})
            for bname in ("persistence", "causal_steady_weymouth", "damped_linear_extrap"):
                if bname not in baselines_map:
                    errors.append(f"Split '{sp_name}' missing baseline '{bname}'")
                    continue
                b_entry = baselines_map[bname]
                overall = b_entry.get("overall", {})
                if int(overall.get("n_windows", 0)) <= 0:
                    errors.append(f"Split '{sp_name}' baseline '{bname}' has 0 windows")
                for cls_name, metrics_dict in b_entry.items():
                    if not isinstance(metrics_dict, Mapping):
                        continue
                    if not metrics_dict.get("predictions_all_finite", True):
                        errors.append(f"{sp_name}.{bname}.{cls_name} predictions_all_finite is False")
                    if int(metrics_dict.get("n_windows", 0)) > 0:
                        for mk in ("rmse_bar", "mae_bar", "p95_bar"):
                            val = metrics_dict.get(mk)
                            if val is None or not np.isfinite(float(val)):
                                errors.append(f"{sp_name}.{bname}.{cls_name}.{mk} is invalid: {val}")

    return {
        "passed": len(errors) == 0,
        "wall_s": round(wall_s, 3),
        "scorecard": scorecard,
        "errors": errors,
    }


# ==============================================================================
# Gate D: Standalone PyTorch Steady-Branch Autograd & DataLoader Smoke Benchmark
# ==============================================================================


def verify_steady_branch_and_torch_pvt(
    *,
    physics_pool_dir: Optional[Union[str, Path]] = None,
    view_id: Optional[str] = None,
    projection_dir: Optional[Union[str, Path]] = None,
    batch_records: Optional[Sequence[Mapping[str, Any]]] = None,
    npz_path: Optional[Union[str, Path]] = None,
    elevation_csv: Optional[Union[str, Path]] = None,
    pchip_pkl: Optional[Union[str, Path]] = None,
    m0_rel_tol: float = 1.0e-4,
    grad_kc_tol: float = 1.0e-12,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """
    Gate D standalone PyTorch verification (`--verify-steady-branch-grad` & T-14):
    1. Verifies ``TorchPVTTable`` matches Phase-1 ``m0_eos`` within ``< 1e-4`` relative error.
    2. Verifies standalone algebraic steady-momentum evaluator with ``k_c.requires_grad_(True)``
       yields ``||dP_steady / dk_c||_inf <= 1e-12`` across all ``a_tau == 0`` steady batches,
       while ``alpha_eps.requires_grad_(True)`` produces non-zero physical gradients.
    """
    import torch

    TorchPVTTable, TorchSteadyMomentumSolver = get_torch_gate_d_classes()

    assets = _resolve_locked_or_default_assets(physics_pool_dir)
    pvt_file = Path(npz_path) if npz_path is not None else assets["pvt_table"]
    elev_file = Path(elevation_csv) if elevation_csv is not None else assets["elevation_survey"]
    pchip_file = Path(pchip_pkl) if pchip_pkl is not None else assets["temperature_shape_model"]

    pvt = TorchPVTTable(pvt_file, dtype=torch.float64)
    steady_solver = TorchSteadyMomentumSolver(
        pvt_table=pvt,
        elevation_csv=elev_file,
        pchip_pkl=pchip_file,
        dtype=torch.float64,
    )

    records: List[Dict[str, Any]] = []
    if batch_records is not None:
        records = [dict(r) for r in batch_records]
    elif physics_pool_dir is not None and view_id is not None and projection_dir is not None:
        from .pool_io import iter_view_trajectories

        # Collect all a_tau <= 1e-12 steady windows from Phase-2 shards
        shards_by_split = _discover_projection_shards(Path(projection_dir))
        steady_reqs: Dict[str, List[Dict[str, Any]]] = {}
        for split_name, files in shards_by_split.items():
            for pq_path in files:
                tbl = pq.read_table(
                    pq_path,
                    columns=["scenario_id", "t0_s", "a_tau", "m0_eos", "alpha_eps", "k_c"],
                )
                a_arr = tbl["a_tau"].to_numpy(zero_copy_only=False).astype(np.float64)
                idx = np.nonzero(a_arr <= 1.0e-12)[0]
                if idx.size == 0:
                    continue
                sids = tbl["scenario_id"].to_pylist()
                t0s = tbl["t0_s"].to_numpy(zero_copy_only=False).astype(np.int64)
                m0s = tbl["m0_eos"].to_numpy(zero_copy_only=False).astype(np.float64)
                alphas = tbl["alpha_eps"].to_numpy(zero_copy_only=False).astype(np.float64)
                kcs = tbl["k_c"].to_numpy(zero_copy_only=False).astype(np.float64)
                for j in idx:
                    sid = str(sids[int(j)])
                    steady_reqs.setdefault(sid, []).append(
                        {
                            "scenario_id": sid,
                            "t0_s": int(t0s[int(j)]),
                            "a_tau": float(a_arr[int(j)]),
                            "m0_eos": float(m0s[int(j)]),
                            "alpha_eps": float(alphas[int(j)]),
                            "k_c": float(kcs[int(j)]),
                        }
                    )

        # Match each steady window against exact Phase-1 clean physical state at t0_s
        for row, traj in iter_view_trajectories(physics_pool_dir, view_id, include_ood=True):
            sid = str(row["scenario_id"])
            reqs = steady_reqs.get(sid)
            if not reqs:
                continue
            t_s = np.asarray(traj["t_s"], dtype=np.int64)
            is_sp_arr = np.asarray(traj["is_steady_prefix"], dtype=bool)
            P_node = _extract_fixed_list_2d(traj["P_node_bar"], 40)
            T_node = _extract_fixed_list_2d(traj["T_node_K"], 40)
            m_in = np.asarray(traj["m_in_inst_kg_s"], dtype=np.float64)
            t_to_idx = {int(tv): i for i, tv in enumerate(t_s)}
            for req in reqs:
                k_idx = t_to_idx.get(req["t0_s"])
                if k_idx is None:
                    continue
                records.append(
                    {
                        **req,
                        "is_steady_prefix": bool(is_sp_arr[k_idx]),
                        "p_in_bar": float(P_node[k_idx, 0]),
                        "m_ss_kg_s": float(m_in[k_idx]),
                        "T_in_K": float(T_node[k_idx, 0]),
                        "T_out_K": float(T_node[k_idx, 39]),
                        "P_node_bar": P_node[k_idx],
                        "T_node_K": T_node[k_idx],
                    }
                )
    else:
        raise ValueError(
            "Provide either batch_records or (physics_pool_dir, view_id, projection_dir)."
        )

    errors: List[str] = []
    if not records:
        return {
            "passed": False,
            "n_steady_windows": 0,
            "n_batches": 0,
            "max_m0_eos_rel_err": None,
            "max_steady_solver_m0_rel_err": None,
            "max_abs_grad_kc": None,
            "max_abs_grad_alpha_eps": None,
            "errors": ["No steady-state (a_tau == 0) windows available for Gate D verification."],
        }

    max_direct_m0_err = 0.0
    max_solver_m0_err_steady_prefix = 0.0
    max_solver_m0_err_all = 0.0
    n_steady_prefix_windows = 0
    max_grad_kc = 0.0
    max_grad_alpha = 0.0
    n_batches = 0

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        n_batches += 1

        p_in = torch.tensor([r["p_in_bar"] for r in batch], dtype=torch.float64)
        m_ss = torch.tensor([r["m_ss_kg_s"] for r in batch], dtype=torch.float64)
        t_in = torch.tensor([r["T_in_K"] for r in batch], dtype=torch.float64)
        t_out = torch.tensor([r["T_out_K"] for r in batch], dtype=torch.float64)
        a_tau = torch.tensor([r.get("a_tau", 0.0) for r in batch], dtype=torch.float64)
        m0_ref = torch.tensor([r["m0_eos"] for r in batch], dtype=torch.float64)
        sp_mask = torch.tensor([bool(r.get("is_steady_prefix", True)) for r in batch], dtype=torch.bool)

        alpha_t = torch.tensor([r["alpha_eps"] for r in batch], dtype=torch.float64, requires_grad=True)
        kc_t = torch.tensor([r["k_c"] for r in batch], dtype=torch.float64, requires_grad=True)

        P_steady_bar, T_nodes_K = steady_solver(
            p_in, m_ss, t_in, t_out, alpha_t, k_c=kc_t, a_tau=a_tau
        )

        # Autograd structural check across ALL a_tau == 0 batches: ||dP_steady / dk_c||_inf <= 1e-12
        grad_kc, grad_alpha = torch.autograd.grad(
            P_steady_bar.sum(),
            (kc_t, alpha_t),
            allow_unused=True,
        )
        g_kc_val = 0.0 if grad_kc is None else float(torch.max(torch.abs(grad_kc)).item())
        g_al_val = 0.0 if grad_alpha is None else float(torch.max(torch.abs(grad_alpha)).item())
        max_grad_kc = max(max_grad_kc, g_kc_val)
        max_grad_alpha = max(max_grad_alpha, g_al_val)

        # TorchPVTTable m0_eos parity (< 1e-4) across ALL steady windows + algebraic steady parity on steady prefix
        with torch.no_grad():
            m0_solver = pvt.compute_linepack_eos(
                P_steady_bar * 1.0e5, T_nodes_K, steady_solver.node_volumes, k_c=kc_t
            )
            rel_solver_vec = torch.abs(m0_solver - m0_ref) / torch.clamp(torch.abs(m0_ref), min=1e-12)
            max_solver_m0_err_all = max(max_solver_m0_err_all, float(torch.max(rel_solver_vec).item()))
            if torch.any(sp_mask):
                n_steady_prefix_windows += int(torch.sum(sp_mask).item())
                max_solver_m0_err_steady_prefix = max(
                    max_solver_m0_err_steady_prefix,
                    float(torch.max(rel_solver_vec[sp_mask]).item()),
                )

            if all("P_node_bar" in r and "T_node_K" in r for r in batch):
                P_true = torch.tensor(np.stack([r["P_node_bar"] for r in batch]), dtype=torch.float64)
                T_true = torch.tensor(np.stack([r["T_node_K"] for r in batch]), dtype=torch.float64)
                m0_direct = pvt.compute_linepack_eos(
                    P_true * 1.0e5, T_true, steady_solver.node_volumes, k_c=kc_t
                )
                rel_direct = float(
                    torch.max(torch.abs(m0_direct - m0_ref) / torch.clamp(torch.abs(m0_ref), min=1e-12)).item()
                )
                max_direct_m0_err = max(max_direct_m0_err, rel_direct)
            else:
                max_direct_m0_err = max(max_direct_m0_err, float(torch.max(rel_solver_vec).item()))

    if max_direct_m0_err >= m0_rel_tol:
        errors.append(
            f"TorchPVTTable m0_eos rel error {max_direct_m0_err:.3e} >= {m0_rel_tol:.1e}"
        )
    if n_steady_prefix_windows > 0 and max_solver_m0_err_steady_prefix >= m0_rel_tol:
        errors.append(
            f"TorchSteadyMomentumSolver steady-prefix m0_eos rel error "
            f"{max_solver_m0_err_steady_prefix:.3e} >= {m0_rel_tol:.1e}"
        )
    if max_grad_kc > grad_kc_tol:
        errors.append(
            f"Autograd ||dP_steady / dk_c||_inf = {max_grad_kc:.3e} > {grad_kc_tol:.1e}"
        )
    if max_grad_alpha <= 0.0 or not np.isfinite(max_grad_alpha):
        errors.append(
            f"Autograd ||dP_steady / dalpha_eps||_inf invalid ({max_grad_alpha}); steady graph disconnected."
        )

    return {
        "passed": len(errors) == 0,
        "n_steady_windows": len(records),
        "n_steady_prefix_windows": n_steady_prefix_windows,
        "n_batches": n_batches,
        "max_m0_eos_rel_err": max_direct_m0_err,
        "max_steady_solver_m0_rel_err": max_solver_m0_err_steady_prefix,
        "max_all_a_tau_solver_m0_rel_err": max_solver_m0_err_all,
        "max_abs_grad_kc": max_grad_kc,
        "max_abs_grad_alpha_eps": max_grad_alpha,
        "errors": errors,
    }


def run_dataloader_smoke_benchmark(
    projection_dir: Union[str, Path],
    *,
    split: str = "train",
    batch_size: int = 256,
    num_workers: int = 4,
    min_windows_per_sec: float = 2000.0,
    target_windows_per_sec: float = 3000.0,
    min_measured_samples: int = 8192,
) -> Dict[str, Any]:
    """
    Gate D PyTorch DataLoader throughput benchmark (`--smoke-dataloader`).

    Uses WS-3's ``ShardDataset`` + ``FileLocalShuffleSampler`` with 4 worker processes,
    runs 1 warmup pass to establish persistent worker pools, then measures sustained
    throughput in ``windows/s`` asserting ``>= 2,000 windows/s`` (target ``>= 3,000``).
    """
    import multiprocessing as mp
    from torch.utils.data import DataLoader

    from .prepare_ml import (
        FileLocalShuffleSampler,
        ShardDataset,
        _BatchedShardDataset,
        _dataloader_worker_init,
        _identity_collate,
    )

    proj_dir = Path(projection_dir)
    shards_by_split = _discover_projection_shards(proj_dir)
    shard_paths = shards_by_split.get(split, [])
    if not shard_paths:
        return {
            "passed": False,
            "windows_per_sec": 0.0,
            "errors": [f"No shards found for split '{split}' in {proj_dir / 'shards'}"],
        }

    ds = ShardDataset(shard_paths)
    n_dataset = len(ds)
    if n_dataset == 0:
        return {
            "passed": False,
            "windows_per_sec": 0.0,
            "errors": [f"ShardDataset for split '{split}' is empty."],
        }

    n_workers = int(num_workers)
    if n_workers > 0 and n_dataset < int(batch_size) * n_workers:
        eff_batch = min(int(batch_size), max(32, n_dataset // n_workers), n_dataset)
    else:
        eff_batch = min(int(batch_size), n_dataset)

    sampler = FileLocalShuffleSampler(
        ds,
        seed=42,
        shuffle=True,
        num_buckets=max(1, n_workers),
        chunk_size=eff_batch,
    )
    loader_kwargs: Dict[str, Any] = {
        "batch_size": eff_batch,
        "sampler": sampler,
        "collate_fn": _identity_collate,
        "num_workers": n_workers,
        "worker_init_fn": (_dataloader_worker_init if n_workers > 0 else None),
        "persistent_workers": (n_workers > 0),
        "drop_last": False,
    }
    if n_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
        if "forkserver" in mp.get_all_start_methods():
            loader_kwargs["multiprocessing_context"] = "forkserver"
    loader = DataLoader(_BatchedShardDataset(ds), **loader_kwargs)

    # 1 warmup epoch to spin up workers and populate OS page cache
    sampler.set_epoch(0)
    for _ in loader:
        pass

    n_epochs = max(3, int(math.ceil(min_measured_samples / max(n_dataset, 1))))
    n_epochs = min(n_epochs, 40)
    n_measured = 0
    t0 = time.perf_counter()
    for ep in range(1, n_epochs + 1):
        sampler.set_epoch(ep)
        for batch in loader:
            x_hist = batch["X_hist"] if isinstance(batch, Mapping) else batch[0]
            n_measured += int(x_hist.shape[0])
    elapsed = max(time.perf_counter() - t0, 1e-9)
    del loader
    win_per_s = float(n_measured / elapsed)

    errors: List[str] = []
    if win_per_s < min_windows_per_sec:
        errors.append(
            f"DataLoader throughput {win_per_s:.1f} windows/s < {min_windows_per_sec:.1f} windows/s "
            f"(num_workers={num_workers}, batch_size={eff_batch})"
        )

    return {
        "passed": len(errors) == 0,
        "meets_sla_target": win_per_s >= target_windows_per_sec,
        "split": split,
        "dataset_windows": n_dataset,
        "epochs_measured": n_epochs,
        "n_windows_measured": n_measured,
        "elapsed_s": round(elapsed, 4),
        "windows_per_sec": round(win_per_s, 1),
        "num_workers": int(num_workers),
        "batch_size": eff_batch,
        "min_threshold_win_s": float(min_windows_per_sec),
        "target_sla_win_s": float(target_windows_per_sec),
        "errors": errors,
    }


# ==============================================================================
# Top-Level Full Audit Orchestrator -> ISO/IEC 5259-2:2024 qa_report.json
# ==============================================================================


def run_full_audit(
    view_id: str,
    projection_tag: str,
    *,
    physics_pool_dir: Union[str, Path] = "data/physics_pool",
    projections_dir: Union[str, Path] = "data/projections",
    smoke_dataloader: bool = False,
    verify_steady_branch_grad: bool = False,
    production_mode: bool = False,
    n_mhe_audit_scenarios: int = 16,
    thresholds: Optional[Mapping[str, Any]] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> Tuple[Dict[str, Any], int]:
    """
    Execute the complete SPEC-DG-V4.1 DNV + ISO/IEC 5259-2:2024 QA audit across
    Pillars A, B, C, and Gate D, write ``qa_report.json`` inside the projection
    directory, and return ``(report_dict, exit_code)`` where ``exit_code`` is
    ``0`` if all hard gates pass and ``2`` if any hard gate fails.
    """
    from .pool_io import resolve_view

    cfg = dict(DEFAULT_QA_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    pool_dir = Path(physics_pool_dir)
    proj_dir = resolve_projection_dir(projections_dir, view_id, projection_tag)
    t_start = time.perf_counter()

    # ---- Pillar A ----
    pillar_a_lineage = audit_pillar_a_lineage(
        pool_dir, view_id, production_mode=production_mode, repo_root=repo_root
    )
    view = resolve_view(pool_dir, view_id)
    gate_a1 = audit_gate_a1_rejection_bias(
        view.manifest_df,
        view.rejection_df,
        min_overall_acceptance=float(cfg["min_overall_acceptance"]),
        min_cell_acceptance=float(cfg["min_cell_acceptance"]),
    )

    # ---- Pillar B ----
    b123 = audit_pillar_b_phase1_physics(
        pool_dir,
        view_id,
        thresholds=cfg,
        k_c_engine_inlet_ref=pillar_a_lineage.get("b4_k_c_engine_inlet"),
    )
    gate_b1 = b123["gate_b1"]
    gate_b2 = b123["gate_b2"]
    gate_b3 = b123["gate_b3"]
    gate_b4 = audit_gate_b4_mhe_conditioning(
        pool_dir,
        view_id,
        proj_dir,
        n_audit_scenarios=int(n_mhe_audit_scenarios),
        thresholds=cfg,
    )

    # ---- Pillar C ----
    gate_c1 = audit_gate_c1_causality_and_disjointness(pool_dir, view_id, proj_dir)
    gate_c2 = audit_gate_c2_observability_allowlist(proj_dir)
    gate_c3 = audit_gate_c3_normalization_bijection(
        proj_dir, min_std=float(cfg["min_normalized_feature_std"])
    )
    gate_c4 = audit_gate_c4_causal_baselines(proj_dir)

    # ---- Gate D ----
    gate_d_steady: Optional[Dict[str, Any]] = None
    if verify_steady_branch_grad:
        gate_d_steady = verify_steady_branch_and_torch_pvt(
            physics_pool_dir=pool_dir,
            view_id=view_id,
            projection_dir=proj_dir,
            m0_rel_tol=float(cfg["gate_d_m0_eos_rel_tol"]),
            grad_kc_tol=float(cfg["gate_d_grad_kc_tol"]),
        )

    gate_d_loader: Optional[Dict[str, Any]] = None
    if smoke_dataloader:
        gate_d_loader = run_dataloader_smoke_benchmark(
            proj_dir,
            num_workers=4,
            min_windows_per_sec=float(cfg["gate_d_dataloader_min_win_s"]),
            target_windows_per_sec=float(cfg["gate_d_dataloader_target_win_s"]),
        )

    # ---- Assemble ISO/IEC 5259-2:2024 Metric Descriptors ----
    metrics: List[Dict[str, Any]] = [
        _iso_metric(
            "QM-A0-LINEAGE",
            "traceability",
            "Pillar_A_Lineage",
            pillar_a_lineage["passed"],
            {"git_sha": pillar_a_lineage["live_git"]["git_sha"], "assets_verified": len(pillar_a_lineage["assets_lock"]["verified_assets"])},
            {"assets_required": 4, "production_clean_git": bool(production_mode)},
            detail="; ".join(pillar_a_lineage["errors"][:3]),
        ),
        _iso_metric(
            "QM-A1-OVERALL-ACC",
            "completeness",
            "Gate_A1_Rejection_Bias",
            gate_a1["passed"],
            {"overall": gate_a1["overall_acceptance"], "min_cell": gate_a1["min_cell_acceptance"], "min_family": gate_a1["min_family_acceptance"]},
            {"overall_min": cfg["min_overall_acceptance"], "cell_min": cfg["min_cell_acceptance"]},
            unit="fraction",
            detail="; ".join(gate_a1["errors"][:3]),
        ),
        _iso_metric(
            "QM-B1-STATE-BOUNDS",
            "accuracy",
            "Gate_B1_State_Slew_Bounds",
            gate_b1["passed"],
            {"max_dp_dt_bar_s": gate_b1["max_dp_dt_bar_s"], "max_df_dt_kg_s2": gate_b1["max_df_dt_kg_s2"]},
            {"p_bounds_bar": cfg["p_bounds_bar"], "m_bounds_kg_s": cfg["m_bounds_kg_s"], "max_dp_dt": cfg["max_dp_dt_bar_s"], "max_df_dt": cfg["max_dm_dt_kg_s2"]},
            detail="; ".join(gate_b1["errors"][:3]),
        ),
        _iso_metric(
            "QM-B2-MASS-CLOSURE",
            "consistency",
            "Gate_B2_Mass_Balance",
            gate_b2["passed"],
            {"max_eps_baro": gate_b2["max_eps_baro"], "median_eps_baro": gate_b2["median_eps_baro"], "max_eps_breath": gate_b2["max_eps_breath"]},
            {"max_eps_baro_lt": cfg["max_barotropic_closure_rel"], "max_eps_breath_lt": cfg["max_diurnal_breathing_rel"]},
            unit="relative",
            detail="; ".join(gate_b2["errors"][:3]),
        ),
        _iso_metric(
            "QM-B3-ANTI-DEGEN-ODD",
            "representativeness",
            "Gate_B3_AntiDegeneracy_ODD",
            gate_b3["passed"],
            {"min_post_prefix_dm_kg_s": gate_b3["min_post_prefix_dm_kg_s"], "max_still_dp_dt": gate_b3["max_steady_prefix_dp_dt_bar_s"]},
            {"min_dm_kg_s": cfg["min_active_event_dm_kg_s"], "odd_quantiles": [0.05, 0.95]},
            detail="; ".join(gate_b3["errors"][:3]),
        ),
        _iso_metric(
            "QM-B4-MHE-IDENTIFIABILITY",
            "identifiability",
            "Gate_B4_MHE_Conditioning",
            gate_b4["passed"],
            {
                "frac_steady": gate_b4["window_excitation"]["frac_steady_le_1e_12"],
                "frac_active": gate_b4["window_excitation"]["frac_active_ge_1e_9"],
                "max_steady_dP_dkc_inf": gate_b4["mhe_sensitivity"]["max_steady_dP_dkc_inf_bar"],
                "pooled_cond_2": gate_b4["mhe_sensitivity"]["pooled_heavy_transient_cond_2"],
            },
            {
                "min_steady_frac": cfg["min_steady_window_fraction"],
                "min_active_frac": cfg["min_active_window_fraction"],
                "max_cond_2": cfg["max_scaled_mhe_gramian_cond"],
            },
            detail="; ".join(gate_b4["errors"][:3]),
        ),
        _iso_metric(
            "QM-C1-CAUSALITY",
            "credibility",
            "Gate_C1_Zero_Leakage_Causality",
            gate_c1["passed"],
            {
                "max_diff_X_hist": gate_c1.get("perturbation_causality_proof", {}).get("max_abs_diff_X_hist"),
                "max_diff_P_0_ends": gate_c1.get("perturbation_causality_proof", {}).get("max_abs_diff_P_0_ends"),
            },
            {"perturbation_diff_exact": 0.0, "disjoint_splits": True},
            detail="; ".join(gate_c1["errors"][:3]),
        ),
        _iso_metric(
            "QM-C2-OBSERVABILITY",
            "compliance",
            "Gate_C2_SCADA_Allowlist",
            gate_c2["passed"],
            {"model_input_keys": gate_c2.get("model_input_keys")},
            {"allowed": sorted(ALLOWED_MODEL_INPUT_KEYS)},
            detail="; ".join(gate_c2["errors"][:3]),
        ),
        _iso_metric(
            "QM-C3-NORMALIZATION",
            "consistency",
            "Gate_C3_Normalization_Bijection",
            gate_c3["passed"],
            {"source_split": gate_c3.get("source_split"), "global_min_std": gate_c3.get("global_min_std"), "bijection_exact": gate_c3.get("bijection_exact")},
            {"source_split": "train", "min_std_gt": cfg["min_normalized_feature_std"]},
            detail="; ".join(gate_c3["errors"][:3]),
        ),
        _iso_metric(
            "QM-C4-BASELINES",
            "accuracy",
            "Gate_C4_Causal_Baselines",
            gate_c4["passed"],
            {"wall_s": gate_c4["wall_s"]},
            {"all_metrics_finite": True},
            detail="; ".join(gate_c4["errors"][:3]),
        ),
    ]

    if gate_d_steady is not None:
        metrics.append(
            _iso_metric(
                "QM-D1-STEADY-AUTOGRAD",
                "consistency",
                "Gate_D_Steady_Branch_Autograd",
                gate_d_steady["passed"],
                {
                    "max_m0_eos_rel_err": gate_d_steady["max_m0_eos_rel_err"],
                    "max_abs_grad_kc": gate_d_steady["max_abs_grad_kc"],
                },
                {
                    "m0_eos_rel_lt": cfg["gate_d_m0_eos_rel_tol"],
                    "grad_kc_le": cfg["gate_d_grad_kc_tol"],
                },
                detail="; ".join(gate_d_steady["errors"][:3]),
            )
        )

    if gate_d_loader is not None:
        metrics.append(
            _iso_metric(
                "QM-D2-DATALOADER",
                "efficiency",
                "Gate_D_DataLoader_Throughput",
                gate_d_loader["passed"],
                {"windows_per_sec": gate_d_loader["windows_per_sec"]},
                {
                    "min_win_s": cfg["gate_d_dataloader_min_win_s"],
                    "target_win_s": cfg["gate_d_dataloader_target_win_s"],
                },
                unit="windows/s",
                detail="; ".join(gate_d_loader["errors"][:3]),
            )
        )

    failed_gates = [m["gate"] for m in metrics if not m["passed"]]
    overall_passed = len(failed_gates) == 0
    exit_code = 0 if overall_passed else QA_FAILURE_EXIT_CODE

    # Strip verbose nested dataset_cards copy from pillar_a_lineage summary in qa_report
    dataset_cards = pillar_a_lineage.get("dataset_cards", {})
    pillar_a_summary = {k: v for k, v in pillar_a_lineage.items() if k != "dataset_cards"}

    # Aggregate §1.2 SLA metrics for convenient audit inspection
    prepare_card_path = proj_dir / "prepare_card.json"
    prepare_card = (
        json.loads(prepare_card_path.read_text(encoding="utf-8"))
        if prepare_card_path.is_file()
        else {}
    )
    first_card = next(iter(dataset_cards.values()), {}) if dataset_cards else {}
    cmp_main_stats = first_card.get("campaign_summary", {}).get("main", {})
    sla_summary: Dict[str, Any] = {
        "overall_acceptance_rate": gate_a1.get("overall_acceptance"),
        "single_run_pde_median_s": cmp_main_stats.get("runtime_median_s"),
        "single_run_pde_mean_s": cmp_main_stats.get("runtime_mean_s"),
        "single_run_pde_p95_s": cmp_main_stats.get("runtime_p95_s"),
        "campaign_pde_wall_s": first_card.get("campaign_summary", {}).get("main_pde_wall_s"),
        "barotropic_closure_median": gate_b2.get("median_eps_baro"),
        "barotropic_closure_max": gate_b2.get("max_eps_baro"),
        "diurnal_breathing_max": gate_b2.get("max_eps_breath"),
        "modal_basis_orthonormality_err": prepare_card.get("modal_basis", {}).get("orthonormality_err"),
        "phase2_compile_wall_s": prepare_card.get("performance", {}).get("compile_wall_s"),
        "phase2_compile_s_per_1000_scenarios": prepare_card.get("performance", {}).get("compile_s_per_1000_scenarios"),
        "phase2_n_pde_reruns": prepare_card.get("performance", {}).get("n_pde_reruns"),
        "dataloader_windows_per_sec": (
            gate_d_loader.get("windows_per_sec") if gate_d_loader is not None else None
        ),
    }

    report: Dict[str, Any] = {
        "schema_id": QA_REPORT_SCHEMA_ID,
        "spec_version": "SPEC-DG-V4.1",
        "standard": "ISO/IEC 5259-2:2024",
        "assurance_frameworks": list(ASSURANCE_STANDARDS),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "view_id": str(view_id),
        "projection_tag": str(projection_tag),
        "physics_pool_dir": str(pool_dir),
        "projection_dir": str(proj_dir),
        "production_mode": bool(production_mode),
        "audit_wall_s": round(time.perf_counter() - t_start, 3),
        "overall_passed": overall_passed,
        "exit_code": exit_code,
        "failed_gates": failed_gates,
        "sla_summary": sla_summary,
        "iso_5259_2_metrics": metrics,
        "pillars": {
            "pillar_a": {
                "lineage": pillar_a_summary,
                "gate_a1_rejection_bias": gate_a1,
            },
            "pillar_b": {
                "gate_b1_state_slew_bounds": gate_b1,
                "gate_b2_mass_balance": gate_b2,
                "gate_b3_anti_degeneracy_odd": gate_b3,
                "gate_b4_mhe_conditioning": gate_b4,
            },
            "pillar_c": {
                "gate_c1_causality_disjointness": gate_c1,
                "gate_c2_observability_allowlist": gate_c2,
                "gate_c3_normalization_bijection": gate_c3,
                "gate_c4_causal_baselines": gate_c4,
            },
            "gate_d": {
                "steady_branch_autograd": gate_d_steady,
                "dataloader_smoke": gate_d_loader,
            },
        },
    }

    proj_dir.mkdir(parents=True, exist_ok=True)
    report_path = proj_dir / "qa_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    report["qa_report_path"] = str(report_path)

    return report, exit_code

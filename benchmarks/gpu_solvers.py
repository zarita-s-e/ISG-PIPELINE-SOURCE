"""
Batched `(B, N)` tensor-vectorized 1-D transient compressible gas pipeline PDE
solvers across NumPy (SIMD CPU), PyTorch (CPU / CUDA eager / `torch.compile`),
and JAX (`jax.vmap` + XLA-fused `jax.lax.scan` on CPU / GPU).

Physics parity:
- Matches `engine/transient_kernels.py`, `engine/properties.py`, and
  `engine/friction.py` to machine precision in IEEE-754 `float64`:
  * Staggered grid with `N` nodal pressures `P` `(B, N)` and `N - 1` segment
    mass flows `m` `(B, N - 1)`, `dx = L / (N - 1)`, endpoint half-cell volumes
    `V_i = w_i * A * dx` with `w = [0.5, 1.0, ..., 1.0, 0.5]` (`sum(V_i) == A * L`).
  * Piecewise-linear time-schedule interpolation with boundary clamping.
  * Prescribed PCHIP non-isothermal profile:
      `T = T_in[:, None] + (T_out - T_in)[:, None] * f_shape[None, :]`
  * Fused O(1) uniform-grid 2-D bilinear PVT lookup via flattened 1-D index
    gather (`grid_flat[idx]`), computing `(p_idx, t_idx, u, v)` once per query.
  * Piecewise Laminar / Haaland Darcy friction (`Re < 1e-3` or non-finite -> `0`,
    `1e-3 <= Re < 2300` -> `64 / Re`, `Re >= 2300` -> Haaland with `+ 1e-30`).
  * Nodal capacitance `C_i = kc_multiplier * w_i * A * dx * clip_pos(drho_dp, 1e-10)`
    and Neumann flow-flow BCs (`m_in(t)`, `m_out(t)`), plus optional Dirichlet
    inlet pressure mode (`bc_mode="dirichlet_p_in"`).

Float32 gauge-pressure conditioning (`use_gauge_state=True`):
- At `P ~ 7.0e6 Pa` (70 bar), raw IEEE-754 `float32` has `1 ULP = 0.5 Pa`,
  truncating small `dt * dP/dt` updates during gentle transients and introducing
  `~0.5 Pa` static segment pressure-difference quantization noise.
- Evolving gauge perturbation `dP_gauge = P - P_ref` (`P_ref = 6.5e6 Pa` by
  default, exact in IEEE-754 `float32`) shifts state magnitudes down by
  `10x-80x` (sub-millipascal dynamic range near `P_ref`) while adding `P_ref`
  inside the PVT lookup and reconstructing `P = float64(dP_gauge) + P_ref` on
  output snapshots.
"""

from __future__ import annotations

import math
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy

from .common import BenchmarkCase, GRAVITY, case_to_batch

# Optional accelerator backends — never fail at import time when absent locally.
try:
    import numba

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover
    numba = None  # type: ignore[assignment]
    NUMBA_AVAILABLE = False

try:
    import torch

    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import jax
    import jax.numpy as jnp

    JAX_AVAILABLE = True
except Exception:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    JAX_AVAILABLE = False

try:
    import cupy

    CUPY_AVAILABLE = True
except Exception:
    cupy = None  # type: ignore[assignment]
    CUPY_AVAILABLE = False


# Exact integer in IEEE-754 binary32 (6,500,000 < 2^24 = 16,777,216).
P_REF_GAUGE_PA: float = 6.5e6

SUPPORTED_BACKENDS: Tuple[str, ...] = (
    "numpy_batched",
    "torch_cpu",
    "torch_cpu_compiled",
    "torch_cuda",
    "torch_cuda_compiled",
    "jax_cpu",
    "jax_gpu",
)

# Dormand-Prince 5(4) (DOPRI5 / SciPy RK45) Butcher tableau constants
_DP_C2 = 1.0 / 5.0
_DP_C3 = 3.0 / 10.0
_DP_C4 = 4.0 / 5.0
_DP_C5 = 8.0 / 9.0

_DP_A21 = 1.0 / 5.0
_DP_A31, _DP_A32 = 3.0 / 40.0, 9.0 / 40.0
_DP_A41, _DP_A42, _DP_A43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
_DP_A51, _DP_A52, _DP_A53, _DP_A54 = (
    19372.0 / 6561.0,
    -25360.0 / 2187.0,
    64448.0 / 6561.0,
    -212.0 / 729.0,
)
_DP_A61, _DP_A62, _DP_A63, _DP_A64, _DP_A65 = (
    9017.0 / 3168.0,
    -355.0 / 33.0,
    46732.0 / 5247.0,
    49.0 / 176.0,
    -5103.0 / 18656.0,
)
# 5th-order advancing weights (FSAL: stage 7 == stage 1 of next step)
_DP_B1 = 35.0 / 384.0
_DP_B3 = 500.0 / 1113.0
_DP_B4 = 125.0 / 192.0
_DP_B5 = -2187.0 / 6784.0
_DP_B6 = 11.0 / 84.0

# Error estimator weights (5th minus embedded 4th order, matching SciPy RK45.E)
_DP_E1 = 71.0 / 57600.0
_DP_E3 = -71.0 / 16695.0
_DP_E4 = 71.0 / 1920.0
_DP_E5 = -17253.0 / 339200.0
_DP_E6 = 22.0 / 525.0
_DP_E7 = -1.0 / 40.0


# ==============================================================================
# 1. Hardware & Accelerator Backend Discovery
# ==============================================================================


def _jax_has_platform(platform_name: str) -> bool:
    if not JAX_AVAILABLE:
        return False
    try:
        devs = jax.devices(platform_name)
        return len(devs) > 0
    except Exception:
        return False


def get_compute_environment() -> Dict[str, Any]:
    """
    Inspect CPU cores, Numba threads, PyTorch (version, CUDA device, VRAM,
    compute capability, `torch.compile`), JAX (version, default backend, XLA
    devices, `jax_enable_x64`), and CuPy availability.

    Guaranteed never to raise even when `torch`, `jax`, or `cupy` are absent.
    """
    env: Dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_count_logical": os.cpu_count() or 1,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "numba_available": NUMBA_AVAILABLE,
        "numba_version": getattr(numba, "__version__", None) if NUMBA_AVAILABLE else None,
        "numba_threads": (
            int(numba.get_num_threads())
            if NUMBA_AVAILABLE and hasattr(numba, "get_num_threads")
            else None
        ),
        # PyTorch
        "torch_available": TORCH_AVAILABLE,
        "torch_version": None,
        "torch_cuda_available": False,
        "torch_device_count": 0,
        "torch_device_name": None,
        "torch_vram_gb": None,
        "torch_compute_capability": None,
        "torch_compile_available": False,
        "torch_tf32_matmul": None,
        # JAX
        "jax_available": JAX_AVAILABLE,
        "jax_version": None,
        "jax_default_backend": None,
        "jax_devices": [],
        "jax_gpu_available": False,
        "jax_enable_x64": None,
        # CuPy
        "cupy_available": CUPY_AVAILABLE,
        "cupy_version": None,
        "cupy_cuda_available": False,
    }

    if TORCH_AVAILABLE:
        try:
            env["torch_version"] = str(torch.__version__)
            env["torch_compile_available"] = bool(hasattr(torch, "compile"))
            cuda_ok = bool(torch.cuda.is_available())
            env["torch_cuda_available"] = cuda_ok
            if cuda_ok:
                cnt = int(torch.cuda.device_count())
                env["torch_device_count"] = cnt
                if cnt > 0:
                    props = torch.cuda.get_device_properties(0)
                    env["torch_device_name"] = str(props.name)
                    env["torch_vram_gb"] = round(
                        float(props.total_memory) / (1024.0 ** 3), 3
                    )
                    env["torch_compute_capability"] = f"{props.major}.{props.minor}"
                if hasattr(torch.backends, "cuda") and hasattr(
                    torch.backends.cuda, "matmul"
                ):
                    env["torch_tf32_matmul"] = bool(
                        torch.backends.cuda.matmul.allow_tf32
                    )
        except Exception as exc:  # pragma: no cover
            env["torch_query_error"] = str(exc)

    if JAX_AVAILABLE:
        try:
            env["jax_version"] = str(jax.__version__)
            env["jax_default_backend"] = str(jax.default_backend())
            devs = jax.devices()
            env["jax_devices"] = [str(d) for d in devs]
            env["jax_gpu_available"] = _jax_has_platform("gpu")
            env["jax_enable_x64"] = bool(getattr(jax.config, "jax_enable_x64", False))
        except Exception as exc:  # pragma: no cover
            env["jax_query_error"] = str(exc)

    if CUPY_AVAILABLE:
        try:
            env["cupy_version"] = str(cupy.__version__)
            env["cupy_cuda_available"] = bool(cupy.cuda.is_available())
        except Exception:  # pragma: no cover
            env["cupy_cuda_available"] = False

    env["available_gpu_backends"] = list_available_gpu_backends()
    return env


def list_available_gpu_backends() -> List[str]:
    """
    Return the ordered list of batched tensor solver backends runnable in the
    current runtime environment. Always includes `"numpy_batched"`.
    """
    backends: List[str] = ["numpy_batched"]
    if TORCH_AVAILABLE:
        backends.append("torch_cpu")
        try:
            if torch.cuda.is_available():
                backends.append("torch_cuda")
                if hasattr(torch, "compile"):
                    backends.append("torch_cuda_compiled")
        except Exception:  # pragma: no cover
            pass
    if JAX_AVAILABLE:
        if _jax_has_platform("cpu"):
            backends.append("jax_cpu")
        if _jax_has_platform("gpu"):
            backends.append("jax_gpu")
    return backends


# ==============================================================================
# 2. Backend-Polymorphic Batched Physics Primitives (NumPy / PyTorch / JAX)
# ==============================================================================


def _is_torch_tensor(x: Any) -> bool:
    return TORCH_AVAILABLE and isinstance(x, torch.Tensor)


def _is_jax_array(x: Any) -> bool:
    return JAX_AVAILABLE and isinstance(x, jax.Array)


def interp_schedule_batch(
    t: Any,
    schedule_t: Any,
    Y_sched: Any,
) -> Any:
    """
    Vectorized piecewise-linear time-schedule interpolation with endpoint
    clamping outside `[schedule_t[0], schedule_t[-1]]`.

    Supports NumPy `ndarray`, PyTorch `Tensor`, and JAX `Array`.
    - `schedule_t`: shape `(K,)` (`K >= 2`), monotonically non-decreasing.
    - `Y_sched`: shape `(B, K)` (or `(..., K)`).
    - Returns: interpolated values at scalar time `t` with shape `(B,)` (or `(...,)`).
    """
    if _is_torch_tensor(Y_sched):
        dtype = Y_sched.dtype
        dev = Y_sched.device
        t_sched = (
            schedule_t.to(device=dev, dtype=dtype)
            if _is_torch_tensor(schedule_t)
            else torch.as_tensor(schedule_t, device=dev, dtype=dtype)
        )
        K = int(t_sched.shape[0])
        t_ten = (
            t.to(device=dev, dtype=dtype).reshape(1)
            if _is_torch_tensor(t)
            else torch.tensor([float(t)], device=dev, dtype=dtype)
        )
        t_c = torch.clamp(t_ten, t_sched[0], t_sched[-1])
        idx = torch.clamp((t_sched <= t_c).to(torch.long).sum().reshape(1) - 1, 0, K - 2)
        t0 = t_sched[idx]
        dt_seg = t_sched[idx + 1] - t0
        denom = torch.where(dt_seg > 0.0, dt_seg, torch.ones_like(dt_seg))
        alpha = torch.clamp((t_c - t0) / denom, 0.0, 1.0).squeeze(0)
        y0 = Y_sched.index_select(-1, idx).squeeze(-1)
        y1 = Y_sched.index_select(-1, idx + 1).squeeze(-1)
        return y0 + alpha * (y1 - y0)

    if _is_jax_array(Y_sched) or _is_jax_array(schedule_t) or _is_jax_array(t):
        dtype = Y_sched.dtype if hasattr(Y_sched, "dtype") else jnp.float64
        t_sched = jnp.asarray(schedule_t, dtype=dtype)
        y_arr = jnp.asarray(Y_sched, dtype=dtype)
        K = int(t_sched.shape[0])
        t_val = jnp.asarray(t, dtype=dtype)
        t_c = jnp.clip(t_val, t_sched[0], t_sched[-1])
        idx = jnp.clip(jnp.searchsorted(t_sched, t_c, side="right") - 1, 0, K - 2)
        t0 = t_sched[idx]
        dt_seg = t_sched[idx + 1] - t0
        denom = jnp.where(dt_seg > 0.0, dt_seg, jnp.asarray(1.0, dtype=dtype))
        alpha = jnp.clip((t_c - t0) / denom, 0.0, 1.0)
        y0 = jnp.take(y_arr, idx, axis=-1)
        y1 = jnp.take(y_arr, idx + 1, axis=-1)
        return y0 + alpha * (y1 - y0)

    # NumPy fast path
    t_sched_np = np.asarray(schedule_t)
    y_np = np.asarray(Y_sched)
    K = int(t_sched_np.shape[0])
    t_f = float(t)
    t_min = float(t_sched_np[0])
    t_max = float(t_sched_np[-1])
    if t_f <= t_min:
        return y_np[..., 0].copy()
    if t_f >= t_max:
        return y_np[..., -1].copy()
    idx_i = int(np.searchsorted(t_sched_np, t_f, side="right")) - 1
    if idx_i < 0:
        idx_i = 0
    elif idx_i > K - 2:
        idx_i = K - 2
    t0_f = float(t_sched_np[idx_i])
    dt_f = float(t_sched_np[idx_i + 1]) - t0_f
    alpha_f = (t_f - t0_f) / dt_f if dt_f > 0.0 else 0.0
    out_dtype = np.dtype(y_np.dtype if y_np.dtype.kind == "f" else np.float64)
    alpha_typed = out_dtype.type(alpha_f)
    y0_np = y_np[..., idx_i].astype(out_dtype, copy=False)
    y1_np = y_np[..., idx_i + 1].astype(out_dtype, copy=False)
    return y0_np + alpha_typed * (y1_np - y0_np)


def fused_bilinear_pvt_batch(
    P: Any,
    T: Any,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    rho_grid: Any,
    drho_dp_grid: Any,
    mu_grid: Any,
    p_offset: float = 0.0,
) -> Tuple[Any, Any, Any]:
    """
    Fused O(1) uniform-grid 2-D bilinear PVT interpolation over arbitrary tensor
    shapes `(B, N)` / `(B, N - 1)` for NumPy, PyTorch, or JAX.

    Computes clamped fractional coordinates `(p_idx, t_idx, u, v)` ONCE per
    element and gathers `(rho, drho_dp, mu)` simultaneously via flattened 1-D
    index gather `table_flat[idx]` matching `engine/properties.py:36-104`.

    When `p_offset != 0.0` (e.g. `P_ref = 6.5e6` for gauge-conditioned `float32`),
    `P` is treated as gauge perturbation `P_abs - p_offset`.
    """
    P_max = float(P_min) + float(nP - 1) * float(dP)
    T_max = float(T_min) + float(nT - 1) * float(dT)
    inv_dP = 1.0 / float(dP)
    inv_dT = 1.0 / float(dT)

    if _is_torch_tensor(P):
        dtype = P.dtype
        dev = P.device
        p_q = P + torch.tensor(p_offset, device=dev, dtype=dtype) if p_offset != 0.0 else P
        t_q = T.to(device=dev, dtype=dtype) if _is_torch_tensor(T) else torch.as_tensor(T, device=dev, dtype=dtype)
        p_c = torch.clamp(p_q, P_min, P_max)
        t_c = torch.clamp(t_q, T_min, T_max)
        p_fl = torch.clamp((p_c - P_min) * inv_dP, 0.0, float(nP - 1))
        t_fl = torch.clamp((t_c - T_min) * inv_dT, 0.0, float(nT - 1))
        p_idx = torch.clamp(torch.floor(p_fl).to(torch.long), 0, nP - 2)
        t_idx = torch.clamp(torch.floor(t_fl).to(torch.long), 0, nT - 2)
        u = torch.clamp(p_fl - p_idx.to(dtype), 0.0, 1.0)
        v = torch.clamp(t_fl - t_idx.to(dtype), 0.0, 1.0)

        idx00 = p_idx * nT + t_idx
        idx10 = idx00 + nT
        idx01 = idx00 + 1
        idx11 = idx10 + 1

        rho_f = torch.as_tensor(rho_grid, device=dev, dtype=dtype).reshape(-1)
        drho_f = torch.as_tensor(drho_dp_grid, device=dev, dtype=dtype).reshape(-1)
        mu_f = torch.as_tensor(mu_grid, device=dev, dtype=dtype).reshape(-1)
        tab3 = torch.stack([rho_f, drho_f, mu_f], dim=-1)

        w00 = ((1.0 - u) * (1.0 - v)).unsqueeze(-1)
        w10 = (u * (1.0 - v)).unsqueeze(-1)
        w01 = ((1.0 - u) * v).unsqueeze(-1)
        w11 = (u * v).unsqueeze(-1)
        out = w00 * tab3[idx00] + w10 * tab3[idx10] + w01 * tab3[idx01] + w11 * tab3[idx11]
        return out[..., 0], out[..., 1], out[..., 2]

    if _is_jax_array(P):
        dtype = P.dtype
        c = lambda val: jnp.asarray(val, dtype=dtype)
        p_q = P + c(p_offset) if p_offset != 0.0 else P
        t_q = jnp.asarray(T, dtype=dtype)
        p_c = jnp.clip(p_q, c(P_min), c(P_max))
        t_c = jnp.clip(t_q, c(T_min), c(T_max))
        p_fl = jnp.clip((p_c - c(P_min)) * c(inv_dP), c(0.0), c(float(nP - 1)))
        t_fl = jnp.clip((t_c - c(T_min)) * c(inv_dT), c(0.0), c(float(nT - 1)))
        p_idx = jnp.clip(jnp.floor(p_fl).astype(jnp.int32), 0, nP - 2)
        t_idx = jnp.clip(jnp.floor(t_fl).astype(jnp.int32), 0, nT - 2)
        u = jnp.clip(p_fl - p_idx.astype(dtype), c(0.0), c(1.0))
        v = jnp.clip(t_fl - t_idx.astype(dtype), c(0.0), c(1.0))

        idx00 = p_idx * jnp.int32(nT) + t_idx
        idx10 = idx00 + jnp.int32(nT)
        idx01 = idx00 + jnp.int32(1)
        idx11 = idx10 + jnp.int32(1)

        tab3 = jnp.stack(
            [
                jnp.asarray(rho_grid, dtype=dtype).reshape(-1),
                jnp.asarray(drho_dp_grid, dtype=dtype).reshape(-1),
                jnp.asarray(mu_grid, dtype=dtype).reshape(-1),
            ],
            axis=-1,
        )
        one = c(1.0)
        w00 = ((one - u) * (one - v))[..., None]
        w10 = (u * (one - v))[..., None]
        w01 = ((one - u) * v)[..., None]
        w11 = (u * v)[..., None]
        out = w00 * tab3[idx00] + w10 * tab3[idx10] + w01 * tab3[idx01] + w11 * tab3[idx11]
        return out[..., 0], out[..., 1], out[..., 2]

    # NumPy implementation
    P_arr = np.asarray(P)
    dtype = np.dtype(P_arr.dtype if P_arr.dtype in (np.float32, np.float64) else np.float64)
    P_arr = P_arr.astype(dtype, copy=False)
    T_arr = np.asarray(T, dtype=dtype)
    tp = dtype.type

    p_q = P_arr + tp(p_offset) if p_offset != 0.0 else P_arr
    p_c = np.clip(p_q, tp(P_min), tp(P_max))
    t_c = np.clip(T_arr, tp(T_min), tp(T_max))
    p_fl = np.clip((p_c - tp(P_min)) * tp(inv_dP), tp(0.0), tp(nP - 1))
    t_fl = np.clip((t_c - tp(T_min)) * tp(inv_dT), tp(0.0), tp(nT - 1))
    p_idx = np.clip(np.floor(p_fl).astype(np.intp), 0, nP - 2)
    t_idx = np.clip(np.floor(t_fl).astype(np.intp), 0, nT - 2)
    u = np.clip(p_fl - p_idx.astype(dtype), tp(0.0), tp(1.0))
    v = np.clip(t_fl - t_idx.astype(dtype), tp(0.0), tp(1.0))

    idx00 = p_idx * nT + t_idx
    idx10 = idx00 + nT
    idx01 = idx00 + 1
    idx11 = idx10 + 1

    tab3 = np.stack(
        [
            np.asarray(rho_grid, dtype=dtype).reshape(-1),
            np.asarray(drho_dp_grid, dtype=dtype).reshape(-1),
            np.asarray(mu_grid, dtype=dtype).reshape(-1),
        ],
        axis=-1,
    )
    one = tp(1.0)
    w00 = ((one - u) * (one - v))[..., None]
    w10 = (u * (one - v))[..., None]
    w01 = ((one - u) * v)[..., None]
    w11 = (u * v)[..., None]
    out = w00 * tab3[idx00] + w10 * tab3[idx10] + w01 * tab3[idx01] + w11 * tab3[idx11]
    return out[..., 0], out[..., 1], out[..., 2]


def haaland_friction_batch(
    m: Any,
    rho_seg: Any,
    mu_seg: Any,
    area: float,
    diameter: float,
    eps_D: float,
) -> Any:
    """
    Vectorized piecewise Laminar / Haaland Darcy friction factor matching
    `engine/friction.py:84-101, 177-183` across NumPy, PyTorch, and JAX:
      - `Re < 1e-3` or non-finite -> `0.0`
      - `1e-3 <= Re < 2300`       -> `64.0 / Re`
      - `Re >= 2300`              -> `(-1.8 * log10((eps_D/3.7)**1.11 + 6.9/Re + 1e-30))**(-2)`
    """
    term1_val = (float(eps_D) / 3.7) ** 1.11

    if _is_torch_tensor(m):
        dtype = m.dtype
        dev = m.device
        c = lambda val: torch.tensor(val, device=dev, dtype=dtype)
        valid_prop = torch.isfinite(rho_seg) & (rho_seg > 0.0) & torch.isfinite(mu_seg) & (mu_seg > 0.0)
        rho_s = torch.where(valid_prop, rho_seg, c(1.0))
        mu_s = torch.where(valid_prop, mu_seg, c(1.0))
        vel = m / (rho_s * c(area))
        re_raw = torch.abs(rho_s * vel * c(diameter) / mu_s)
        valid_re = valid_prop & torch.isfinite(re_raw) & (re_raw >= 1.0e-3)
        re_safe = torch.clamp(torch.where(valid_re, re_raw, c(1.0)), min=1.0e-3)
        f_lam = c(64.0) / re_safe
        f_inv_sqrt = c(-1.8) * torch.log10(c(term1_val) + c(6.9) / re_safe + c(1.0e-30))
        f_turb = c(1.0) / (f_inv_sqrt * f_inv_sqrt)
        return torch.where(valid_re, torch.where(re_raw < 2300.0, f_lam, f_turb), c(0.0))

    if _is_jax_array(m):
        dtype = m.dtype
        c = lambda val: jnp.asarray(val, dtype=dtype)
        valid_prop = jnp.isfinite(rho_seg) & (rho_seg > c(0.0)) & jnp.isfinite(mu_seg) & (mu_seg > c(0.0))
        rho_s = jnp.where(valid_prop, rho_seg, c(1.0))
        mu_s = jnp.where(valid_prop, mu_seg, c(1.0))
        vel = m / (rho_s * c(area))
        re_raw = jnp.abs(rho_s * vel * c(diameter) / mu_s)
        valid_re = valid_prop & jnp.isfinite(re_raw) & (re_raw >= c(1.0e-3))
        re_safe = jnp.maximum(jnp.where(valid_re, re_raw, c(1.0)), c(1.0e-3))
        f_lam = c(64.0) / re_safe
        f_inv_sqrt = c(-1.8) * jnp.log10(c(term1_val) + c(6.9) / re_safe + c(1.0e-30))
        f_turb = c(1.0) / (f_inv_sqrt * f_inv_sqrt)
        return jnp.where(valid_re, jnp.where(re_raw < c(2300.0), f_lam, f_turb), c(0.0))

    # NumPy implementation (zero warnings on Re == 0 or NaN mu)
    m_np = np.asarray(m)
    dtype = np.dtype(m_np.dtype if m_np.dtype in (np.float32, np.float64) else np.float64)
    tp = dtype.type
    m_np = m_np.astype(dtype, copy=False)
    rho_np = np.asarray(rho_seg, dtype=dtype)
    mu_np = np.asarray(mu_seg, dtype=dtype)

    valid_prop = np.isfinite(rho_np) & (rho_np > tp(0.0)) & np.isfinite(mu_np) & (mu_np > tp(0.0))
    rho_s = np.where(valid_prop, rho_np, tp(1.0))
    mu_s = np.where(valid_prop, mu_np, tp(1.0))
    vel = m_np / (rho_s * tp(area))
    re_raw = np.abs(rho_s * vel * tp(diameter) / mu_s)
    valid_re = valid_prop & np.isfinite(re_raw) & (re_raw >= tp(1.0e-3))
    re_safe = np.maximum(np.where(valid_re, re_raw, tp(1.0)), tp(1.0e-3))
    f_lam = tp(64.0) / re_safe
    f_inv_sqrt = tp(-1.8) * np.log10(tp(term1_val) + tp(6.9) / re_safe + tp(1.0e-30))
    f_turb = tp(1.0) / (f_inv_sqrt * f_inv_sqrt)
    return np.where(valid_re, np.where(re_raw < tp(2300.0), f_lam, f_turb), tp(0.0))


# ==============================================================================
# 3. Shared Batch Normalization & CFL Helpers
# ==============================================================================


def _normalize_batch_input(
    batch_or_case: Dict[str, Any] | BenchmarkCase,
    bc_mode: str = "auto",
) -> Tuple[Dict[str, Any], str]:
    if isinstance(batch_or_case, BenchmarkCase):
        batch = case_to_batch(batch_or_case)
    elif isinstance(batch_or_case, dict):
        batch = batch_or_case
    else:
        raise TypeError(
            f"Expected batch_dict (dict) or BenchmarkCase, got {type(batch_or_case)!r}"
        )

    if bc_mode == "auto":
        resolved_bc = "neumann_flow" if "m_in_sched" in batch else "dirichlet_p_in"
    elif bc_mode in ("neumann_flow", "dirichlet_p_in"):
        resolved_bc = bc_mode
    else:
        raise ValueError(
            f"Unknown bc_mode {bc_mode!r}. Expected 'auto', 'neumann_flow', or 'dirichlet_p_in'."
        )
    return batch, resolved_bc


def _resolve_rk4_dt(
    dt: Optional[float],
    dx: float,
    kc_multiplier: float,
) -> float:
    cfl_ceiling = 0.90 * math.sqrt(2.0 * max(kc_multiplier, 1e-6)) * dx / 380.0
    if dt is None:
        return float(min(5.0, 0.80 * cfl_ceiling))
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    return float(min(float(dt), cfl_ceiling))


def _resolve_initial_rk45_step(
    max_step: float,
    dx: float,
    kc_multiplier: float,
    dt_out: float,
) -> float:
    cfl_est = 0.55 * math.sqrt(2.0 * max(kc_multiplier, 1e-6)) * dx / 380.0
    return float(max(1.0e-3, min(float(max_step), cfl_est, float(dt_out))))


# ==============================================================================
# 4. NumpyBatchedSolver — Vectorized `(B, N)` SIMD CPU Solver
# ==============================================================================


class NumpyBatchedSolver:
    """
     Batched `(B, N)` NumPy solver executing vectorized array kernels across all
    `B` scenarios simultaneously in `float64` or `float32` (with optional
    gauge-pressure conditioning `P - P_ref`).
    """

    def __init__(
        self,
        batch_dict: Dict[str, Any] | BenchmarkCase,
        dtype: str = "float64",
        use_gauge_state: bool = False,
        p_ref: float = P_REF_GAUGE_PA,
        bc_mode: str = "auto",
    ) -> None:
        if dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'.")

        batch, resolved_bc = _normalize_batch_input(batch_dict, bc_mode=bc_mode)
        self.batch = batch
        self.bc_mode = resolved_bc
        self.dtype_name = dtype
        self.np_dtype = np.dtype(np.float64 if dtype == "float64" else np.float32)
        self.tp = self.np_dtype.type
        self.use_gauge_state = bool(use_gauge_state)
        self.p_ref_f64 = float(p_ref) if self.use_gauge_state else 0.0
        self.p_ref_tp = self.tp(self.p_ref_f64)

        self.B = int(batch["P_init"].shape[0])
        self.N = int(batch["n_nodes"])
        self.nM = self.N - 1
        self.t_end = float(batch["t_end"])
        self.dt_out = float(batch["dt_out"])
        self.t_eval = np.ascontiguousarray(batch["t_eval"], dtype=np.float64)

        self.area_f = float(batch["area"])
        self.diameter_f = float(batch["diameter"])
        self.dx_f = float(batch["dx"])
        self.kc_f = float(batch.get("kc_multiplier", 1.0))
        self.g_f = float(batch.get("g", GRAVITY))
        rough_mult = float(batch.get("roughness_multiplier", 1.0))
        self.eps_D_f = float(
            batch.get("eps_D", float(batch["roughness"]) * rough_mult / self.diameter_f)
        )

        # Pre-typed constants for inner RHS
        tp = self.tp
        self.area = tp(self.area_f)
        self.diameter = tp(self.diameter_f)
        self.dx = tp(self.dx_f)
        self.inv_L_seg = tp(self.area_f / self.dx_f)
        self.kc_V_node = tp(self.kc_f * self.area_f * self.dx_f)
        w_nodes = np.ones(self.N, dtype=np.float64)
        if self.N >= 2:
            w_nodes[0] = 0.5
            w_nodes[-1] = 0.5
        self.kc_V_nodes_row = np.ascontiguousarray(
            (self.kc_f * (w_nodes * (self.area_f * self.dx_f)))[None, :],
            dtype=self.np_dtype,
        )
        self.fric_coeff = tp(
            self.dx_f / (2.0 * self.diameter_f * self.area_f * self.area_f)
        )
        self.haaland_term1 = tp((self.eps_D_f / 3.7) ** 1.11)

        self.f_shape_row = np.ascontiguousarray(batch["f_shape"], dtype=self.np_dtype)[
            None, :
        ]
        dz_f64 = np.asarray(batch["dz"], dtype=np.float64)
        self.g_dz_row = np.ascontiguousarray(
            (self.g_f * dz_f64)[None, :], dtype=self.np_dtype
        )

        # PVT uniform grid constants & flattened contiguous lookup arrays
        P_grid = np.asarray(batch["P_grid"], dtype=np.float64)
        T_grid = np.asarray(batch["T_grid"], dtype=np.float64)
        self.nP = int(P_grid.shape[0])
        self.nT = int(T_grid.shape[0])
        P_min_f = float(P_grid[0])
        dP_f = float(P_grid[1] - P_grid[0])
        T_min_f = float(T_grid[0])
        dT_f = float(T_grid[1] - T_grid[0])

        self.P_min = tp(P_min_f)
        self.P_max = tp(P_min_f + (self.nP - 1) * dP_f)
        self.inv_dP = tp(1.0 / dP_f)
        # Pre-shifted offset (P_ref - P_min) avoids adding P_ref then subtracting P_min in FP32
        self.p_shift_minus_pmin = tp(self.p_ref_f64 - P_min_f)
        self.p_gauge_min = tp(P_min_f - self.p_ref_f64)
        self.p_gauge_max = tp((P_min_f + (self.nP - 1) * dP_f) - self.p_ref_f64)
        self.nP_m1 = tp(self.nP - 1)

        self.T_min = tp(T_min_f)
        self.T_max = tp(T_min_f + (self.nT - 1) * dT_f)
        self.inv_dT = tp(1.0 / dT_f)
        self.nT_m1 = tp(self.nT - 1)

        self.zero = tp(0.0)
        self.half = tp(0.5)
        self.one = tp(1.0)
        self.two = tp(2.0)
        self.inv_six = tp(1.0 / 6.0)
        self.eps_drho = tp(1.0e-10)
        self.re_floor = tp(1.0e-3)
        self.re_turb = tp(2300.0)
        self.c_64 = tp(64.0)
        self.c_m18 = tp(-1.8)
        self.c_69 = tp(6.9)
        self.c_log_reg = tp(1.0e-30)

        self.drho_flat = np.ascontiguousarray(
            np.asarray(batch["drho_dp_grid"]).reshape(-1), dtype=self.np_dtype
        )
        self.rho_flat = np.ascontiguousarray(
            np.asarray(batch["rho_grid"]).reshape(-1), dtype=self.np_dtype
        )
        self.mu_flat = np.ascontiguousarray(
            np.asarray(batch["mu_grid"]).reshape(-1), dtype=self.np_dtype
        )

        # Schedules stacked into (4, B, K) for single-index lookup per stage
        self.schedule_t = np.ascontiguousarray(batch["schedule_t"], dtype=np.float64)
        self.K = int(self.schedule_t.shape[0])
        inlet_sched = (
            batch["m_in_sched"] if self.bc_mode == "neumann_flow" else batch["P_in_sched"]
        )
        self.bc_sched = np.ascontiguousarray(
            np.stack(
                [
                    inlet_sched,
                    batch["m_out_sched"],
                    batch["T_in_sched"],
                    batch["T_out_sched"],
                ],
                axis=0,
            ),
            dtype=self.np_dtype,
        )

        # Initial state (subtract P_ref in float64 BEFORE casting to float32!)
        P_init_f64 = np.asarray(batch["P_init"], dtype=np.float64)
        if self.use_gauge_state:
            self.p0_state = np.ascontiguousarray(
                P_init_f64 - self.p_ref_f64, dtype=self.np_dtype
            )
        else:
            self.p0_state = np.ascontiguousarray(P_init_f64, dtype=self.np_dtype)
        self.m0_state = np.ascontiguousarray(batch["m_init"], dtype=self.np_dtype)

    def _eval_schedules(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_sched = self.schedule_t
        if t <= t_sched[0]:
            vals = self.bc_sched[:, :, 0]
        elif t >= t_sched[-1]:
            vals = self.bc_sched[:, :, -1]
        else:
            idx = int(np.searchsorted(t_sched, t, side="right")) - 1
            if idx < 0:
                idx = 0
            elif idx > self.K - 2:
                idx = self.K - 2
            t0 = t_sched[idx]
            dt_seg = t_sched[idx + 1] - t0
            alpha = self.tp((t - t0) / dt_seg if dt_seg > 0.0 else 0.0)
            y0 = self.bc_sched[:, :, idx]
            y1 = self.bc_sched[:, :, idx + 1]
            vals = y0 + alpha * (y1 - y0)
        return vals[0], vals[1], vals[2], vals[3]

    def _pvt_coords(self, p_state_q: np.ndarray, t_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        zero = self.zero
        one = self.one
        if self.use_gauge_state:
            p_c = np.minimum(np.maximum(p_state_q, self.p_gauge_min), self.p_gauge_max)
            p_fl = (p_c + self.p_shift_minus_pmin) * self.inv_dP
        else:
            p_c = np.minimum(np.maximum(p_state_q, self.P_min), self.P_max)
            p_fl = (p_c - self.P_min) * self.inv_dP
        p_fl = np.minimum(np.maximum(p_fl, zero), self.nP_m1)

        t_c = np.minimum(np.maximum(t_q, self.T_min), self.T_max)
        t_fl = np.minimum(np.maximum((t_c - self.T_min) * self.inv_dT, zero), self.nT_m1)

        p_idx = np.minimum(np.maximum(np.floor(p_fl).astype(np.intp), 0), self.nP - 2)
        t_idx = np.minimum(np.maximum(np.floor(t_fl).astype(np.intp), 0), self.nT - 2)
        u = np.minimum(np.maximum(p_fl - p_idx.astype(self.np_dtype), zero), one)
        v = np.minimum(np.maximum(t_fl - t_idx.astype(self.np_dtype), zero), one)
        idx00 = p_idx * self.nT + t_idx
        return idx00, u, v

    def rhs(
        self, t: float, p_state: np.ndarray, m_state: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        one = self.one
        zero = self.zero
        half = self.half
        nT = self.nT

        bc_in, m_out, T_in, T_out = self._eval_schedules(t)

        if self.bc_mode == "dirichlet_p_in":
            p_eff = p_state.copy()
            p_eff[:, 0] = bc_in - self.p_ref_tp if self.use_gauge_state else bc_in
        else:
            p_eff = p_state

        # 1. Prescribed spatial temperature profile (B, N)
        T_nodes = T_in[:, None] + (T_out - T_in)[:, None] * self.f_shape_row

        # 2. Nodal capacitance C_i = kc * A * dx * max(drho_dp, 1e-10)
        idx_n, u_n, v_n = self._pvt_coords(p_eff, T_nodes)
        drho_f = self.drho_flat
        om_u_n = one - u_n
        om_v_n = one - v_n
        drho_dp = (
            om_u_n * om_v_n * drho_f.take(idx_n)
            + u_n * om_v_n * drho_f.take(idx_n + nT)
            + om_u_n * v_n * drho_f.take(idx_n + 1)
            + u_n * v_n * drho_f.take(idx_n + (nT + 1))
        )
        drho_safe = np.where(
            np.isfinite(drho_dp) & (drho_dp > zero), drho_dp, self.eps_drho
        )
        cap = self.kc_V_nodes_row * drho_safe

        # 3. Mass conservation dP/dt (B, N)
        dp_dt = np.empty_like(p_eff)
        if self.bc_mode == "neumann_flow":
            dp_dt[:, 0] = (bc_in - m_state[:, 0]) / cap[:, 0]
        else:
            dp_dt[:, 0] = zero
        dp_dt[:, 1:-1] = (m_state[:, :-1] - m_state[:, 1:]) / cap[:, 1:-1]
        dp_dt[:, -1] = (m_state[:, -1] - m_out) / cap[:, -1]

        # 4. Segment midpoint PVT (rho, mu) via shared bilinear weights + 1-D fast `.take`
        p_seg = half * (p_eff[:, :-1] + p_eff[:, 1:])
        T_seg = half * (T_nodes[:, :-1] + T_nodes[:, 1:])
        idx_s, u_s, v_s = self._pvt_coords(p_seg, T_seg)
        idx10 = idx_s + nT
        idx01 = idx_s + 1
        idx11 = idx_s + (nT + 1)
        om_u_s = one - u_s
        om_v_s = one - v_s
        w00 = om_u_s * om_v_s
        w10 = u_s * om_v_s
        w01 = om_u_s * v_s
        w11 = u_s * v_s

        rho_f = self.rho_flat
        mu_f = self.mu_flat
        rho_seg = (
            w00 * rho_f.take(idx_s)
            + w10 * rho_f.take(idx10)
            + w01 * rho_f.take(idx01)
            + w11 * rho_f.take(idx11)
        )
        mu_seg = (
            w00 * mu_f.take(idx_s)
            + w10 * mu_f.take(idx10)
            + w01 * mu_f.take(idx01)
            + w11 * mu_f.take(idx11)
        )

        # 5. Piecewise Laminar / Haaland Darcy friction
        valid_rho = np.isfinite(rho_seg) & (rho_seg > zero)
        valid_mu = np.isfinite(mu_seg) & (mu_seg > zero)
        valid_prop = valid_rho & valid_mu
        rho_s = np.where(valid_rho, rho_seg, one)
        mu_s = np.where(valid_mu, mu_seg, one)

        vel = m_state / (rho_s * self.area)
        re_raw = np.abs(rho_s * vel * self.diameter / mu_s)
        valid_re = valid_prop & np.isfinite(re_raw) & (re_raw >= self.re_floor)
        re_safe = np.maximum(np.where(valid_re, re_raw, one), self.re_floor)
        f_lam = self.c_64 / re_safe
        f_inv_sqrt = self.c_m18 * np.log10(
            self.haaland_term1 + self.c_69 / re_safe + self.c_log_reg
        )
        f_turb = one / (f_inv_sqrt * f_inv_sqrt)
        f_seg = np.where(
            valid_re, np.where(re_raw < self.re_turb, f_lam, f_turb), zero
        )

        # 6. Momentum conservation dm/dt (B, N - 1)
        dp_seg = p_eff[:, :-1] - p_eff[:, 1:]
        fric_term = (f_seg * self.fric_coeff / rho_s) * m_state * np.abs(m_state)
        grav_term = rho_s * self.g_dz_row
        dm_dt = np.where(
            valid_rho, self.inv_L_seg * (dp_seg - fric_term - grav_term), zero
        )
        return dp_dt, dm_dt

    def _rk4_run(self, dt_eff: float, t_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
        tp = self.tp
        half = tp(0.5)
        two = tp(2.0)
        inv_six = tp(1.0 / 6.0)

        n_out = int(t_eval.shape[0])
        P_hist = np.empty((self.B, n_out, self.N), dtype=self.np_dtype)
        m_hist = np.empty((self.B, n_out, self.nM), dtype=self.np_dtype)

        p = self.p0_state.copy()
        m = self.m0_state.copy()
        P_hist[:, 0, :] = p
        m_hist[:, 0, :] = m

        n_steps = 0
        n_fev = 0

        for idx_out in range(n_out - 1):
            t_start = float(t_eval[idx_out])
            t_target = float(t_eval[idx_out + 1])
            dt_iv = t_target - t_start
            n_sub = max(1, int(math.ceil((dt_iv - 1.0e-12) / dt_eff)))
            h_f = dt_iv / n_sub
            h = tp(h_f)
            half_h = half * h
            h_six = h * inv_six

            for sub in range(n_sub):
                t_c = t_start + sub * h_f
                k1_p, k1_m = self.rhs(t_c, p, m)
                k2_p, k2_m = self.rhs(
                    t_c + 0.5 * h_f, p + half_h * k1_p, m + half_h * k1_m
                )
                k3_p, k3_m = self.rhs(
                    t_c + 0.5 * h_f, p + half_h * k2_p, m + half_h * k2_m
                )
                k4_p, k4_m = self.rhs(t_c + h_f, p + h * k3_p, m + h * k3_m)

                p = p + h_six * (k1_p + two * k2_p + two * k3_p + k4_p)
                m = m + h_six * (k1_m + two * k2_m + two * k3_m + k4_m)
                if self.bc_mode == "dirichlet_p_in":
                    bc_in_end, _, _, _ = self._eval_schedules(t_c + h_f)
                    p[:, 0] = (
                        bc_in_end - self.p_ref_tp if self.use_gauge_state else bc_in_end
                    )
                n_steps += 1
                n_fev += 4

            P_hist[:, idx_out + 1, :] = p
            m_hist[:, idx_out + 1, :] = m

        return P_hist, m_hist, n_steps, n_fev

    def _rk45_run(
        self,
        rtol: float,
        atol: float,
        max_step: float,
        t_eval: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
        tp = self.tp
        n_out = int(t_eval.shape[0])
        P_hist = np.empty((self.B, n_out, self.N), dtype=self.np_dtype)
        m_hist = np.empty((self.B, n_out, self.nM), dtype=self.np_dtype)

        p = self.p0_state.copy()
        m = self.m0_state.copy()
        P_hist[:, 0, :] = p
        m_hist[:, 0, :] = m

        a21 = tp(_DP_A21)
        a31, a32 = tp(_DP_A31), tp(_DP_A32)
        a41, a42, a43 = tp(_DP_A41), tp(_DP_A42), tp(_DP_A43)
        a51, a52, a53, a54 = tp(_DP_A51), tp(_DP_A52), tp(_DP_A53), tp(_DP_A54)
        a61, a62, a63, a64, a65 = (
            tp(_DP_A61),
            tp(_DP_A62),
            tp(_DP_A63),
            tp(_DP_A64),
            tp(_DP_A65),
        )
        b1, b3, b4, b5, b6 = (
            tp(_DP_B1),
            tp(_DP_B3),
            tp(_DP_B4),
            tp(_DP_B5),
            tp(_DP_B6),
        )
        e1, e3, e4, e5, e6, e7 = (
            tp(_DP_E1),
            tp(_DP_E3),
            tp(_DP_E4),
            tp(_DP_E5),
            tp(_DP_E6),
            tp(_DP_E7),
        )

        dim_state = float(2 * self.N - 1)
        h_min = 1.0e-5
        h_prop = _resolve_initial_rk45_step(
            max_step=max_step,
            dx=self.dx_f,
            kc_multiplier=self.kc_f,
            dt_out=self.dt_out,
        )

        t = float(t_eval[0])
        k1_p, k1_m = self.rhs(t, p, m)
        n_fev = 1
        n_steps = 0
        n_rejected = 0

        for idx_out in range(n_out - 1):
            t_target = float(t_eval[idx_out + 1])
            while t < t_target - 1.0e-11:
                rem = t_target - t
                clipped = h_prop >= rem
                h_f = rem if clipped else h_prop
                h = tp(h_f)

                k2_p, k2_m = self.rhs(
                    t + _DP_C2 * h_f, p + h * a21 * k1_p, m + h * a21 * k1_m
                )
                k3_p, k3_m = self.rhs(
                    t + _DP_C3 * h_f,
                    p + h * (a31 * k1_p + a32 * k2_p),
                    m + h * (a31 * k1_m + a32 * k2_m),
                )
                k4_p, k4_m = self.rhs(
                    t + _DP_C4 * h_f,
                    p + h * (a41 * k1_p + a42 * k2_p + a43 * k3_p),
                    m + h * (a41 * k1_m + a42 * k2_m + a43 * k3_m),
                )
                k5_p, k5_m = self.rhs(
                    t + _DP_C5 * h_f,
                    p + h * (a51 * k1_p + a52 * k2_p + a53 * k3_p + a54 * k4_p),
                    m + h * (a51 * k1_m + a52 * k2_m + a53 * k3_m + a54 * k4_m),
                )
                k6_p, k6_m = self.rhs(
                    t + h_f,
                    p
                    + h
                    * (
                        a61 * k1_p
                        + a62 * k2_p
                        + a63 * k3_p
                        + a64 * k4_p
                        + a65 * k5_p
                    ),
                    m
                    + h
                    * (
                        a61 * k1_m
                        + a62 * k2_m
                        + a63 * k3_m
                        + a64 * k4_m
                        + a65 * k5_m
                    ),
                )

                p_try = p + h * (
                    b1 * k1_p + b3 * k3_p + b4 * k4_p + b5 * k5_p + b6 * k6_p
                )
                m_try = m + h * (
                    b1 * k1_m + b3 * k3_m + b4 * k4_m + b5 * k5_m + b6 * k6_m
                )
                t_next = t_target if clipped else (t + h_f)
                if self.bc_mode == "dirichlet_p_in":
                    bc_in_end, _, _, _ = self._eval_schedules(t_next)
                    p_try[:, 0] = (
                        bc_in_end - self.p_ref_tp if self.use_gauge_state else bc_in_end
                    )

                k7_p, k7_m = self.rhs(t_next, p_try, m_try)
                n_fev += 6

                err_p = h * (
                    e1 * k1_p
                    + e3 * k3_p
                    + e4 * k4_p
                    + e5 * k5_p
                    + e6 * k6_p
                    + e7 * k7_p
                )
                err_m = h * (
                    e1 * k1_m
                    + e3 * k3_m
                    + e4 * k4_m
                    + e5 * k5_m
                    + e6 * k6_m
                    + e7 * k7_m
                )

                # Scale pressure tolerances by absolute pressure so gauge conditioning
                # preserves the exact physical tolerance metric as absolute state.
                if self.use_gauge_state:
                    p_mag = np.maximum(
                        np.abs(p.astype(np.float64) + self.p_ref_f64),
                        np.abs(p_try.astype(np.float64) + self.p_ref_f64),
                    )
                else:
                    p_mag = np.maximum(np.abs(p), np.abs(p_try)).astype(
                        np.float64, copy=False
                    )
                m_mag = np.maximum(np.abs(m), np.abs(m_try)).astype(
                    np.float64, copy=False
                )

                sc_p = atol + rtol * p_mag
                sc_m = atol + rtol * m_mag
                err_sq_b = (
                    np.sum((err_p.astype(np.float64) / sc_p) ** 2, axis=1)
                    + np.sum((err_m.astype(np.float64) / sc_m) ** 2, axis=1)
                ) / dim_state
                err_norm = float(np.sqrt(np.max(err_sq_b)))

                if err_norm <= 1.0 or h_f <= h_min:
                    t = t_next
                    p = p_try
                    m = m_try
                    k1_p = k7_p
                    k1_m = k7_m
                    n_steps += 1

                    fac = 5.0 if err_norm == 0.0 else 0.9 * (err_norm ** (-0.2))
                    fac = min(5.0, max(0.2, fac))
                    h_cand = h_f * fac
                    if clipped:
                        h_prop = min(float(max_step), max(h_prop, h_cand))
                    else:
                        h_prop = min(float(max_step), max(h_min, h_cand))
                else:
                    n_rejected += 1
                    fac = max(0.2, min(0.5, 0.9 * (err_norm ** (-0.2))))
                    h_prop = max(h_min, h_f * fac)

            P_hist[:, idx_out + 1, :] = p
            m_hist[:, idx_out + 1, :] = m

        return P_hist, m_hist, n_steps, n_fev, n_rejected

    def solve(
        self,
        integrator: str = "rk4",
        dt: Optional[float] = 5.0,
        rtol: float = 1e-4,
        atol: float = 1e-6,
        max_step: float = 14.0,
        warmup: bool = True,
    ) -> Dict[str, Any]:
        integ = integrator.lower()
        if integ not in ("rk4", "rk45"):
            raise ValueError(f"Unsupported integrator {integrator!r}; expected 'rk4' or 'rk45'.")

        dt_eff = _resolve_rk4_dt(dt, self.dx_f, self.kc_f)
        compile_warmup_s = 0.0
        if warmup:
            tw0 = time.perf_counter()
            t_warm = np.array([0.0, min(self.dt_out, 2.0 * dt_eff)], dtype=np.float64)
            if integ == "rk4":
                self._rk4_run(dt_eff, t_warm)
            else:
                self._rk45_run(rtol, atol, max_step, t_warm)
            compile_warmup_s = time.perf_counter() - tw0

        ts0 = time.perf_counter()
        if integ == "rk4":
            P_raw, m_raw, n_steps, n_fev = self._rk4_run(dt_eff, self.t_eval)
            n_rej = 0
        else:
            P_raw, m_raw, n_steps, n_fev, n_rej = self._rk45_run(
                rtol, atol, max_step, self.t_eval
            )
        solve_wall_s = time.perf_counter() - ts0

        P_f64 = P_raw.astype(np.float64)
        if self.use_gauge_state:
            P_f64 = P_f64 + self.p_ref_f64
        m_f64 = m_raw.astype(np.float64)

        return _format_result_dict(
            backend="numpy_batched",
            integrator=integ,
            dtype=self.dtype_name,
            use_gauge_state=self.use_gauge_state,
            p_ref_f64=self.p_ref_f64,
            B=self.B,
            N=self.N,
            t_end=self.t_end,
            t_eval=self.t_eval,
            P_f64=P_f64,
            m_f64=m_f64,
            solve_wall_s=solve_wall_s,
            compile_warmup_s=compile_warmup_s,
            n_steps=n_steps,
            n_rhs_evals=n_fev,
            n_rejected=n_rej,
            dt_effective=dt_eff if integ == "rk4" else float(max_step),
        )


# ==============================================================================
# 5. TorchBatchedSolver — PyTorch CPU / CUDA Eager & `torch.compile` Solver
# ==============================================================================


class TorchBatchedSolver:
    """
    Batched `(B, N)` PyTorch solver supporting `cpu` and `cuda`, `torch.float64`
    and `torch.float32`, `rk4` and lockstep Dormand-Prince `rk45`, optional
    `torch.compile` kernel fusion, `torch.inference_mode()`, and exact hardware
    `torch.cuda.Event(enable_timing=True)` / `torch.cuda.synchronize()` timing.
    """

    def __init__(
        self,
        batch_dict: Dict[str, Any] | BenchmarkCase,
        device: str = "cuda",
        compiled: bool = False,
        dtype: str = "float64",
        use_gauge_state: bool = False,
        p_ref: float = P_REF_GAUGE_PA,
        bc_mode: str = "auto",
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is not installed in this environment. Run on Google Colab "
                "or install `torch` to use TorchBatchedSolver."
            )
        if dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'.")

        batch, resolved_bc = _normalize_batch_input(batch_dict, bc_mode=bc_mode)
        self.batch = batch
        self.bc_mode = resolved_bc
        self.device_str = device
        self.is_cuda = device.startswith("cuda")
        if self.is_cuda and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device for TorchBatchedSolver, but torch.cuda.is_available() is False.")

        self.device = torch.device(device)
        self.compiled = bool(compiled)
        self.dtype_name = dtype
        self.torch_dtype = torch.float64 if dtype == "float64" else torch.float32
        self.use_gauge_state = bool(use_gauge_state)
        self.p_ref_f64 = float(p_ref) if self.use_gauge_state else 0.0

        self.B = int(batch["P_init"].shape[0])
        self.N = int(batch["n_nodes"])
        self.nM = self.N - 1
        self.t_end = float(batch["t_end"])
        self.dt_out = float(batch["dt_out"])
        self.t_eval_np = np.ascontiguousarray(batch["t_eval"], dtype=np.float64)

        self.area_f = float(batch["area"])
        self.diameter_f = float(batch["diameter"])
        self.dx_f = float(batch["dx"])
        self.kc_f = float(batch.get("kc_multiplier", 1.0))
        self.g_f = float(batch.get("g", GRAVITY))
        rough_mult = float(batch.get("roughness_multiplier", 1.0))
        self.eps_D_f = float(
            batch.get("eps_D", float(batch["roughness"]) * rough_mult / self.diameter_f)
        )

        with torch.no_grad():
            c = lambda val: torch.tensor(val, device=self.device, dtype=self.torch_dtype)
            self.zero = c(0.0)
            self.half = c(0.5)
            self.one = c(1.0)
            self.two = c(2.0)
            self.inv_six = c(1.0 / 6.0)
            self.eps_drho = c(1.0e-10)
            self.re_floor = c(1.0e-3)
            self.re_turb = c(2300.0)
            self.c_64 = c(64.0)
            self.c_m18 = c(-1.8)
            self.c_69 = c(6.9)
            self.c_log_reg = c(1.0e-30)

            # Pre-stored Dormand-Prince 5(4) Butcher tableau scalar tensors
            self.dp_c2, self.dp_c3, self.dp_c4, self.dp_c5 = (
                c(_DP_C2),
                c(_DP_C3),
                c(_DP_C4),
                c(_DP_C5),
            )
            self.dp_a21 = c(_DP_A21)
            self.dp_a31, self.dp_a32 = c(_DP_A31), c(_DP_A32)
            self.dp_a41, self.dp_a42, self.dp_a43 = c(_DP_A41), c(_DP_A42), c(_DP_A43)
            self.dp_a51, self.dp_a52, self.dp_a53, self.dp_a54 = (
                c(_DP_A51),
                c(_DP_A52),
                c(_DP_A53),
                c(_DP_A54),
            )
            self.dp_a61, self.dp_a62, self.dp_a63, self.dp_a64, self.dp_a65 = (
                c(_DP_A61),
                c(_DP_A62),
                c(_DP_A63),
                c(_DP_A64),
                c(_DP_A65),
            )
            self.dp_b1, self.dp_b3, self.dp_b4, self.dp_b5, self.dp_b6 = (
                c(_DP_B1),
                c(_DP_B3),
                c(_DP_B4),
                c(_DP_B5),
                c(_DP_B6),
            )
            self.dp_e1, self.dp_e3, self.dp_e4, self.dp_e5, self.dp_e6, self.dp_e7 = (
                c(_DP_E1),
                c(_DP_E3),
                c(_DP_E4),
                c(_DP_E5),
                c(_DP_E6),
                c(_DP_E7),
            )
            self.dp_dim_c = c(float(2 * self.N - 1))

            self.p_ref_ten = c(self.p_ref_f64)
            self.area = c(self.area_f)
            self.diameter = c(self.diameter_f)
            self.inv_L_seg = c(self.area_f / self.dx_f)
            self.kc_V_node = c(self.kc_f * self.area_f * self.dx_f)
            w_nodes_np = np.ones(self.N, dtype=np.float64)
            if self.N >= 2:
                w_nodes_np[0] = 0.5
                w_nodes_np[-1] = 0.5
            self.kc_V_nodes_row = torch.as_tensor(
                self.kc_f * (w_nodes_np * (self.area_f * self.dx_f)),
                device=self.device,
                dtype=self.torch_dtype,
            ).unsqueeze(0)
            self.fric_coeff = c(
                self.dx_f / (2.0 * self.diameter_f * self.area_f * self.area_f)
            )
            self.haaland_term1 = c((self.eps_D_f / 3.7) ** 1.11)

            self.f_shape_row = torch.as_tensor(
                batch["f_shape"], device=self.device, dtype=self.torch_dtype
            ).unsqueeze(0)
            dz_np = np.asarray(batch["dz"], dtype=np.float64)
            self.g_dz_row = torch.as_tensor(
                self.g_f * dz_np, device=self.device, dtype=self.torch_dtype
            ).unsqueeze(0)

            P_grid = np.asarray(batch["P_grid"], dtype=np.float64)
            T_grid = np.asarray(batch["T_grid"], dtype=np.float64)
            self.nP = int(P_grid.shape[0])
            self.nT = int(T_grid.shape[0])
            P_min_f = float(P_grid[0])
            dP_f = float(P_grid[1] - P_grid[0])
            T_min_f = float(T_grid[0])
            dT_f = float(T_grid[1] - T_grid[0])

            self.P_min = c(P_min_f)
            self.P_max = c(P_min_f + (self.nP - 1) * dP_f)
            self.inv_dP = c(1.0 / dP_f)
            self.p_shift_minus_pmin = c(self.p_ref_f64 - P_min_f)
            self.p_gauge_min = c(P_min_f - self.p_ref_f64)
            self.p_gauge_max = c((P_min_f + (self.nP - 1) * dP_f) - self.p_ref_f64)
            self.nP_m1 = c(float(self.nP - 1))

            self.T_min = c(T_min_f)
            self.T_max = c(T_min_f + (self.nT - 1) * dT_f)
            self.inv_dT = c(1.0 / dT_f)
            self.nT_m1 = c(float(self.nT - 1))

            self.drho_flat = torch.as_tensor(
                np.asarray(batch["drho_dp_grid"]).reshape(-1),
                device=self.device,
                dtype=self.torch_dtype,
            ).contiguous()
            self.rho_mu_flat = torch.as_tensor(
                np.stack(
                    [
                        np.asarray(batch["rho_grid"]).reshape(-1),
                        np.asarray(batch["mu_grid"]).reshape(-1),
                    ],
                    axis=-1,
                ),
                device=self.device,
                dtype=self.torch_dtype,
            ).contiguous()

            sched_t_np = np.ascontiguousarray(batch["schedule_t"], dtype=np.float64)
            self.K = int(sched_t_np.shape[0])
            self.schedule_t = torch.as_tensor(
                sched_t_np, device=self.device, dtype=self.torch_dtype
            ).contiguous()
            dt_seg_np = np.diff(sched_t_np)
            inv_dt_np = np.where(dt_seg_np > 0.0, 1.0 / np.maximum(dt_seg_np, 1e-30), 0.0)
            self.inv_dt_sched = torch.as_tensor(
                inv_dt_np, device=self.device, dtype=self.torch_dtype
            ).contiguous()

            inlet_sched = (
                batch["m_in_sched"] if self.bc_mode == "neumann_flow" else batch["P_in_sched"]
            )
            bc_stack_np = np.stack(
                [
                    inlet_sched,
                    batch["m_out_sched"],
                    batch["T_in_sched"],
                    batch["T_out_sched"],
                ],
                axis=0,
            )
            self.bc_sched = torch.as_tensor(
                bc_stack_np, device=self.device, dtype=self.torch_dtype
            ).contiguous()

            P_init_f64 = np.asarray(batch["P_init"], dtype=np.float64)
            p0_np = P_init_f64 - self.p_ref_f64 if self.use_gauge_state else P_init_f64
            self.p0_state = torch.as_tensor(
                p0_np, device=self.device, dtype=self.torch_dtype
            ).contiguous()
            self.m0_state = torch.as_tensor(
                batch["m_init"], device=self.device, dtype=self.torch_dtype
            ).contiguous()

        self._rhs_callable = self._rhs_eager
        self._rk4_step_callable = self._rk4_step_eager
        self._rk45_step_callable = self._rk45_step_eager
        if self.compiled and hasattr(torch, "compile"):
            self._rhs_callable = torch.compile(self._rhs_eager)
            self._rk4_step_callable = torch.compile(self._rk4_step_eager)
            self._rk45_step_callable = torch.compile(self._rk45_step_eager)

    def _eval_schedules_ten(self, t_1d: Any) -> Tuple[Any, Any, Any, Any]:
        t_c = torch.clamp(t_1d, self.schedule_t[0], self.schedule_t[-1])
        idx = torch.clamp(
            (self.schedule_t <= t_c).to(torch.long).sum().reshape(1) - 1,
            0,
            self.K - 2,
        )
        t0 = self.schedule_t[idx]
        alpha = torch.clamp((t_c - t0) * self.inv_dt_sched[idx], 0.0, 1.0).squeeze(0)
        y0 = self.bc_sched.index_select(2, idx).squeeze(2)
        y1 = self.bc_sched.index_select(2, idx + 1).squeeze(2)
        vals = y0 + alpha * (y1 - y0)
        return vals[0], vals[1], vals[2], vals[3]

    def _pvt_coords_ten(self, p_q: Any, t_q: Any) -> Tuple[Any, Any, Any]:
        if self.use_gauge_state:
            p_c = torch.clamp(p_q, self.p_gauge_min, self.p_gauge_max)
            p_fl = torch.clamp(
                (p_c + self.p_shift_minus_pmin) * self.inv_dP, 0.0, float(self.nP - 1)
            )
        else:
            p_c = torch.clamp(p_q, self.P_min, self.P_max)
            p_fl = torch.clamp(
                (p_c - self.P_min) * self.inv_dP, 0.0, float(self.nP - 1)
            )
        t_c = torch.clamp(t_q, self.T_min, self.T_max)
        t_fl = torch.clamp((t_c - self.T_min) * self.inv_dT, 0.0, float(self.nT - 1))

        p_idx = torch.clamp(torch.floor(p_fl).to(torch.long), 0, self.nP - 2)
        t_idx = torch.clamp(torch.floor(t_fl).to(torch.long), 0, self.nT - 2)
        u = torch.clamp(p_fl - p_idx.to(self.torch_dtype), 0.0, 1.0)
        v = torch.clamp(t_fl - t_idx.to(self.torch_dtype), 0.0, 1.0)
        idx00 = p_idx * self.nT + t_idx
        return idx00, u, v

    def _rhs_eager(self, t_1d: Any, p_state: Any, m_state: Any) -> Tuple[Any, Any]:
        one = self.one
        zero = self.zero
        half = self.half
        nT = self.nT

        bc_in, m_out, T_in, T_out = self._eval_schedules_ten(t_1d)
        if self.bc_mode == "dirichlet_p_in":
            p_in_val = bc_in - self.p_ref_ten if self.use_gauge_state else bc_in
            p_eff = torch.cat([p_in_val.unsqueeze(1), p_state[:, 1:]], dim=1)
        else:
            p_eff = p_state

        T_nodes = T_in.unsqueeze(1) + (T_out - T_in).unsqueeze(1) * self.f_shape_row

        idx_n, u_n, v_n = self._pvt_coords_ten(p_eff, T_nodes)
        drho_f = self.drho_flat
        drho_dp = (
            (one - u_n) * (one - v_n) * drho_f[idx_n]
            + u_n * (one - v_n) * drho_f[idx_n + nT]
            + (one - u_n) * v_n * drho_f[idx_n + 1]
            + u_n * v_n * drho_f[idx_n + nT + 1]
        )
        drho_safe = torch.where(
            torch.isfinite(drho_dp) & (drho_dp > zero), drho_dp, self.eps_drho
        )
        cap = self.kc_V_nodes_row * drho_safe

        if self.bc_mode == "neumann_flow":
            inflow = torch.cat([bc_in.unsqueeze(1), m_state], dim=1)
            outflow = torch.cat([m_state, m_out.unsqueeze(1)], dim=1)
            dp_dt = (inflow - outflow) / cap
        else:
            dp_int = (m_state[:, :-1] - m_state[:, 1:]) / cap[:, 1:-1]
            dp_end = ((m_state[:, -1] - m_out) / cap[:, -1]).unsqueeze(1)
            dp_dt = torch.cat([ torch.zeros_like(dp_end), dp_int, dp_end ], dim=1)

        p_seg = half * (p_eff[:, :-1] + p_eff[:, 1:])
        T_seg = half * (T_nodes[:, :-1] + T_nodes[:, 1:])
        idx_s, u_s, v_s = self._pvt_coords_ten(p_seg, T_seg)
        rm_f = self.rho_mu_flat
        w00 = ((one - u_s) * (one - v_s)).unsqueeze(-1)
        w10 = (u_s * (one - v_s)).unsqueeze(-1)
        w01 = ((one - u_s) * v_s).unsqueeze(-1)
        w11 = (u_s * v_s).unsqueeze(-1)
        rm_seg = (
            w00 * rm_f[idx_s]
            + w10 * rm_f[idx_s + nT]
            + w01 * rm_f[idx_s + 1]
            + w11 * rm_f[idx_s + nT + 1]
        )
        rho_seg = rm_seg[..., 0]
        mu_seg = rm_seg[..., 1]

        valid_rho = torch.isfinite(rho_seg) & (rho_seg > zero)
        valid_mu = torch.isfinite(mu_seg) & (mu_seg > zero)
        valid_prop = valid_rho & valid_mu
        rho_s = torch.where(valid_rho, rho_seg, one)
        mu_s = torch.where(valid_mu, mu_seg, one)

        vel = m_state / (rho_s * self.area)
        re_raw = torch.abs(rho_s * vel * self.diameter / mu_s)
        valid_re = valid_prop & torch.isfinite(re_raw) & (re_raw >= self.re_floor)
        re_safe = torch.clamp(torch.where(valid_re, re_raw, one), min=1.0e-3)
        f_lam = self.c_64 / re_safe
        f_inv_sqrt = self.c_m18 * torch.log10(
            self.haaland_term1 + self.c_69 / re_safe + self.c_log_reg
        )
        f_turb = one / (f_inv_sqrt * f_inv_sqrt)
        f_seg = torch.where(
            valid_re, torch.where(re_raw < self.re_turb, f_lam, f_turb), zero
        )

        dp_seg = p_eff[:, :-1] - p_eff[:, 1:]
        fric_term = (f_seg * self.fric_coeff / rho_s) * m_state * torch.abs(m_state)
        grav_term = rho_s * self.g_dz_row
        dm_dt = torch.where(
            valid_rho, self.inv_L_seg * (dp_seg - fric_term - grav_term), zero
        )
        return dp_dt, dm_dt

    def _rk4_step_eager(self, t_1d: Any, h_1d: Any, p: Any, m: Any) -> Tuple[Any, Any]:
        half_h = self.half * h_1d
        h_six = h_1d * self.inv_six
        two = self.two

        k1_p, k1_m = self._rhs_eager(t_1d, p, m)
        k2_p, k2_m = self._rhs_eager(
            t_1d + half_h, p + half_h * k1_p, m + half_h * k1_m
        )
        k3_p, k3_m = self._rhs_eager(
            t_1d + half_h, p + half_h * k2_p, m + half_h * k2_m
        )
        k4_p, k4_m = self._rhs_eager(t_1d + h_1d, p + h_1d * k3_p, m + h_1d * k3_m)

        p_next = p + h_six * (k1_p + two * k2_p + two * k3_p + k4_p)
        m_next = m + h_six * (k1_m + two * k2_m + two * k3_m + k4_m)
        if self.bc_mode == "dirichlet_p_in":
            bc_in_end, _, _, _ = self._eval_schedules_ten(t_1d + h_1d)
            p_in_val = bc_in_end - self.p_ref_ten if self.use_gauge_state else bc_in_end
            p_next = torch.cat([p_in_val.unsqueeze(1), p_next[:, 1:]], dim=1)
        return p_next, m_next

    def _rk4_run(self, dt_eff: float, t_eval: np.ndarray) -> Tuple[Any, Any, int, int]:
        n_out = int(t_eval.shape[0])
        P_hist = torch.empty(
            (self.B, n_out, self.N), device=self.device, dtype=self.torch_dtype
        )
        m_hist = torch.empty(
            (self.B, n_out, self.nM), device=self.device, dtype=self.torch_dtype
        )

        p = self.p0_state.clone()
        m = self.m0_state.clone()
        P_hist[:, 0, :] = p
        m_hist[:, 0, :] = m

        n_steps = 0
        n_fev = 0
        step_fn = self._rk4_step_callable

        for idx_out in range(n_out - 1):
            t_start = float(t_eval[idx_out])
            t_target = float(t_eval[idx_out + 1])
            dt_iv = t_target - t_start
            n_sub = max(1, int(math.ceil((dt_iv - 1.0e-12) / dt_eff)))
            h_f = dt_iv / n_sub
            t_curr = torch.tensor([t_start], device=self.device, dtype=self.torch_dtype)
            h_ten = torch.tensor([h_f], device=self.device, dtype=self.torch_dtype)

            for _ in range(n_sub):
                p, m = step_fn(t_curr, h_ten, p, m)
                t_curr = t_curr + h_ten
                n_steps += 1
                n_fev += 4

            P_hist[:, idx_out + 1, :] = p
            m_hist[:, idx_out + 1, :] = m

        return P_hist, m_hist, n_steps, n_fev

    def _rk45_step_eager(
        self,
        t_1d: Any,
        h_1d: Any,
        t_next_1d: Any,
        p: Any,
        m: Any,
        k1_p: Any,
        k1_m: Any,
        rtol_ten: Any,
        atol_ten: Any,
    ) -> Tuple[Any, Any, Any, Any, Any]:
        c2, c3, c4, c5 = self.dp_c2, self.dp_c3, self.dp_c4, self.dp_c5
        a21 = self.dp_a21
        a31, a32 = self.dp_a31, self.dp_a32
        a41, a42, a43 = self.dp_a41, self.dp_a42, self.dp_a43
        a51, a52, a53, a54 = self.dp_a51, self.dp_a52, self.dp_a53, self.dp_a54
        a61, a62, a63, a64, a65 = (
            self.dp_a61,
            self.dp_a62,
            self.dp_a63,
            self.dp_a64,
            self.dp_a65,
        )
        b1, b3, b4, b5, b6 = (
            self.dp_b1,
            self.dp_b3,
            self.dp_b4,
            self.dp_b5,
            self.dp_b6,
        )
        e1, e3, e4, e5, e6, e7 = (
            self.dp_e1,
            self.dp_e3,
            self.dp_e4,
            self.dp_e5,
            self.dp_e6,
            self.dp_e7,
        )
        dim_c = self.dp_dim_c

        k2_p, k2_m = self._rhs_eager(
            t_1d + c2 * h_1d, p + h_1d * a21 * k1_p, m + h_1d * a21 * k1_m
        )
        k3_p, k3_m = self._rhs_eager(
            t_1d + c3 * h_1d,
            p + h_1d * (a31 * k1_p + a32 * k2_p),
            m + h_1d * (a31 * k1_m + a32 * k2_m),
        )
        k4_p, k4_m = self._rhs_eager(
            t_1d + c4 * h_1d,
            p + h_1d * (a41 * k1_p + a42 * k2_p + a43 * k3_p),
            m + h_1d * (a41 * k1_m + a42 * k2_m + a43 * k3_m),
        )
        k5_p, k5_m = self._rhs_eager(
            t_1d + c5 * h_1d,
            p + h_1d * (a51 * k1_p + a52 * k2_p + a53 * k3_p + a54 * k4_p),
            m + h_1d * (a51 * k1_m + a52 * k2_m + a53 * k3_m + a54 * k4_m),
        )
        k6_p, k6_m = self._rhs_eager(
            t_1d + h_1d,
            p
            + h_1d
            * (a61 * k1_p + a62 * k2_p + a63 * k3_p + a64 * k4_p + a65 * k5_p),
            m
            + h_1d
            * (a61 * k1_m + a62 * k2_m + a63 * k3_m + a64 * k4_m + a65 * k5_m),
        )

        p_try = p + h_1d * (
            b1 * k1_p + b3 * k3_p + b4 * k4_p + b5 * k5_p + b6 * k6_p
        )
        m_try = m + h_1d * (
            b1 * k1_m + b3 * k3_m + b4 * k4_m + b5 * k5_m + b6 * k6_m
        )
        if self.bc_mode == "dirichlet_p_in":
            bc_in_end, _, _, _ = self._eval_schedules_ten(t_next_1d)
            p_in_val = (
                bc_in_end - self.p_ref_ten if self.use_gauge_state else bc_in_end
            )
            p_try = torch.cat([p_in_val.unsqueeze(1), p_try[:, 1:]], dim=1)

        k7_p, k7_m = self._rhs_eager(t_next_1d, p_try, m_try)

        err_p = h_1d * (
            e1 * k1_p + e3 * k3_p + e4 * k4_p + e5 * k5_p + e6 * k6_p + e7 * k7_p
        )
        err_m = h_1d * (
            e1 * k1_m + e3 * k3_m + e4 * k4_m + e5 * k5_m + e6 * k6_m + e7 * k7_m
        )

        if self.use_gauge_state:
            p_mag = torch.maximum(
                torch.abs(p + self.p_ref_ten), torch.abs(p_try + self.p_ref_ten)
            )
        else:
            p_mag = torch.maximum(torch.abs(p), torch.abs(p_try))
        m_mag = torch.maximum(torch.abs(m), torch.abs(m_try))

        sc_p = atol_ten + rtol_ten * p_mag
        sc_m = atol_ten + rtol_ten * m_mag
        err_sq_b = (
            torch.sum((err_p / sc_p) ** 2, dim=1)
            + torch.sum((err_m / sc_m) ** 2, dim=1)
        ) / dim_c
        err_norm_ten = torch.sqrt(torch.max(err_sq_b))
        return p_try, m_try, k7_p, k7_m, err_norm_ten

    def _rk45_run(
        self,
        rtol: float,
        atol: float,
        max_step: float,
        t_eval: np.ndarray,
    ) -> Tuple[Any, Any, int, int, int]:
        n_out = int(t_eval.shape[0])
        P_hist = torch.empty(
            (self.B, n_out, self.N), device=self.device, dtype=self.torch_dtype
        )
        m_hist = torch.empty(
            (self.B, n_out, self.nM), device=self.device, dtype=self.torch_dtype
        )

        p = self.p0_state.clone()
        m = self.m0_state.clone()
        P_hist[:, 0, :] = p
        m_hist[:, 0, :] = m

        h_min = 1.0e-5
        h_prop = _resolve_initial_rk45_step(
            max_step=max_step,
            dx=self.dx_f,
            kc_multiplier=self.kc_f,
            dt_out=self.dt_out,
        )

        rtol_ten = torch.tensor(rtol, device=self.device, dtype=self.torch_dtype)
        atol_ten = torch.tensor(atol, device=self.device, dtype=self.torch_dtype)
        rhs_fn = self._rhs_callable
        rk45_step_fn = self._rk45_step_callable

        t = float(t_eval[0])
        t_ten = torch.tensor([t], device=self.device, dtype=self.torch_dtype)
        k1_p, k1_m = rhs_fn(t_ten, p, m)
        n_fev = 1
        n_steps = 0
        n_rejected = 0

        for idx_out in range(n_out - 1):
            t_target = float(t_eval[idx_out + 1])
            while t < t_target - 1.0e-11:
                rem = t_target - t
                clipped = h_prop >= rem
                h_f = rem if clipped else h_prop
                t_next = t_target if clipped else (t + h_f)

                h_ten = torch.tensor([h_f], device=self.device, dtype=self.torch_dtype)
                t_next_ten = torch.tensor(
                    [t_next], device=self.device, dtype=self.torch_dtype
                )
                p_try, m_try, k7_p, k7_m, err_norm_ten = rk45_step_fn(
                    t_ten, h_ten, t_next_ten, p, m, k1_p, k1_m, rtol_ten, atol_ten
                )
                n_fev += 6
                err_norm = float(err_norm_ten.item())

                if err_norm <= 1.0 or h_f <= h_min:
                    t = t_next
                    t_ten = t_next_ten
                    p = p_try
                    m = m_try
                    k1_p = k7_p
                    k1_m = k7_m
                    n_steps += 1

                    fac = 5.0 if err_norm == 0.0 else 0.9 * (err_norm ** (-0.2))
                    fac = min(5.0, max(0.2, fac))
                    h_cand = h_f * fac
                    if clipped:
                        h_prop = min(float(max_step), max(h_prop, h_cand))
                    else:
                        h_prop = min(float(max_step), max(h_min, h_cand))
                else:
                    n_rejected += 1
                    fac = max(0.2, min(0.5, 0.9 * (err_norm ** (-0.2))))
                    h_prop = max(h_min, h_f * fac)

            P_hist[:, idx_out + 1, :] = p
            m_hist[:, idx_out + 1, :] = m

        return P_hist, m_hist, n_steps, n_fev, n_rejected

    def solve(
        self,
        integrator: str = "rk4",
        dt: Optional[float] = 5.0,
        rtol: float = 1e-4,
        atol: float = 1e-6,
        max_step: float = 14.0,
        warmup: bool = True,
    ) -> Dict[str, Any]:
        integ = integrator.lower()
        if integ not in ("rk4", "rk45"):
            raise ValueError(f"Unsupported integrator {integrator!r}; expected 'rk4' or 'rk45'.")

        dt_eff = _resolve_rk4_dt(dt, self.dx_f, self.kc_f)
        backend_label = (
            f"torch_{'cuda' if self.is_cuda else 'cpu'}{'_compiled' if self.compiled else ''}"
        )

        grad_ctx = torch.no_grad() if self.compiled else torch.inference_mode()
        with grad_ctx:
            compile_warmup_s = 0.0
            if warmup:
                if self.is_cuda:
                    torch.cuda.synchronize(self.device)
                tw0 = time.perf_counter()
                t_warm = np.array(
                    [0.0, min(self.dt_out, 2.0 * dt_eff)], dtype=np.float64
                )
                if integ == "rk4":
                    self._rk4_run(dt_eff, t_warm)
                else:
                    self._rk45_run(rtol, atol, max_step, t_warm)
                if self.is_cuda:
                    torch.cuda.synchronize(self.device)
                compile_warmup_s = time.perf_counter() - tw0

            if self.is_cuda:
                torch.cuda.synchronize(self.device)
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                if integ == "rk4":
                    P_ten, m_ten, n_steps, n_fev = self._rk4_run(dt_eff, self.t_eval_np)
                    n_rej = 0
                else:
                    P_ten, m_ten, n_steps, n_fev, n_rej = self._rk45_run(
                        rtol, atol, max_step, self.t_eval_np
                    )
                end_evt.record()
                torch.cuda.synchronize(self.device)
                solve_wall_s = float(start_evt.elapsed_time(end_evt)) * 1.0e-3
            else:
                ts0 = time.perf_counter()
                if integ == "rk4":
                    P_ten, m_ten, n_steps, n_fev = self._rk4_run(dt_eff, self.t_eval_np)
                    n_rej = 0
                else:
                    P_ten, m_ten, n_steps, n_fev, n_rej = self._rk45_run(
                        rtol, atol, max_step, self.t_eval_np
                    )
                solve_wall_s = time.perf_counter() - ts0

            P_f64 = P_ten.detach().cpu().numpy().astype(np.float64)
            if self.use_gauge_state:
                P_f64 = P_f64 + self.p_ref_f64
            m_f64 = m_ten.detach().cpu().numpy().astype(np.float64)

        return _format_result_dict(
            backend=backend_label,
            integrator=integ,
            dtype=self.dtype_name,
            use_gauge_state=self.use_gauge_state,
            p_ref_f64=self.p_ref_f64,
            B=self.B,
            N=self.N,
            t_end=self.t_end,
            t_eval=self.t_eval_np,
            P_f64=P_f64,
            m_f64=m_f64,
            solve_wall_s=solve_wall_s,
            compile_warmup_s=compile_warmup_s,
            n_steps=n_steps,
            n_rhs_evals=n_fev,
            n_rejected=n_rej,
            dt_effective=dt_eff if integ == "rk4" else float(max_step),
        )


# ==============================================================================
# 6. JaxBatchedSolver — `jax.vmap` + XLA-Fused `jax.lax.scan` Solver
# ==============================================================================


class JaxBatchedSolver:
    """
    Batched `(B, N)` JAX XLA solver compiling the ENTIRE multi-step transient
    integration into a single fused `jax.lax.scan` XLA executable vectorized
    across `B` via `jax.vmap`, with zero Python host-device roundtrips per step
    and `.block_until_ready()` timing separation.
    """

    def __init__(
        self,
        batch_dict: Dict[str, Any] | BenchmarkCase,
        platform_name: str = "gpu",
        dtype: str = "float64",
        use_gauge_state: bool = False,
        p_ref: float = P_REF_GAUGE_PA,
        bc_mode: str = "auto",
    ) -> None:
        if not JAX_AVAILABLE:
            raise ImportError(
                "JAX is not installed in this environment. Run on Google Colab "
                "or install `jax` / `jaxlib` to use JaxBatchedSolver."
            )
        if dtype not in ("float64", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'.")

        if dtype == "float64":
            jax.config.update("jax_enable_x64", True)

        devs = jax.devices(platform_name)
        if len(devs) == 0:
            raise RuntimeError(f"No JAX devices available for platform {platform_name!r}.")
        self.device = devs[0]
        self.platform_name = platform_name

        batch, resolved_bc = _normalize_batch_input(batch_dict, bc_mode=bc_mode)
        self.batch = batch
        self.bc_mode = resolved_bc
        self.dtype_name = dtype
        self.jnp_dtype = jnp.float64 if dtype == "float64" else jnp.float32
        self.use_gauge_state = bool(use_gauge_state)
        self.p_ref_f64 = float(p_ref) if self.use_gauge_state else 0.0

        self.B = int(batch["P_init"].shape[0])
        self.N = int(batch["n_nodes"])
        self.nM = self.N - 1
        self.t_end = float(batch["t_end"])
        self.dt_out = float(batch["dt_out"])
        self.t_eval_np = np.ascontiguousarray(batch["t_eval"], dtype=np.float64)

        self.area_f = float(batch["area"])
        self.diameter_f = float(batch["diameter"])
        self.dx_f = float(batch["dx"])
        self.kc_f = float(batch.get("kc_multiplier", 1.0))
        self.g_f = float(batch.get("g", GRAVITY))
        rough_mult = float(batch.get("roughness_multiplier", 1.0))
        self.eps_D_f = float(
            batch.get("eps_D", float(batch["roughness"]) * rough_mult / self.diameter_f)
        )

        P_grid = np.asarray(batch["P_grid"], dtype=np.float64)
        T_grid = np.asarray(batch["T_grid"], dtype=np.float64)
        self.nP = int(P_grid.shape[0])
        self.nT = int(T_grid.shape[0])
        self.P_min_f = float(P_grid[0])
        self.dP_f = float(P_grid[1] - P_grid[0])
        self.T_min_f = float(T_grid[0])
        self.dT_f = float(T_grid[1] - T_grid[0])

        put = lambda arr: jax.device_put(
            jnp.asarray(arr, dtype=self.jnp_dtype), self.device
        )

        self.f_shape_dev = put(batch["f_shape"])
        self.g_dz_dev = put(self.g_f * np.asarray(batch["dz"], dtype=np.float64))
        self.drho_flat_dev = put(np.asarray(batch["drho_dp_grid"]).reshape(-1))
        self.rho_mu_flat_dev = put(
            np.stack(
                [
                    np.asarray(batch["rho_grid"]).reshape(-1),
                    np.asarray(batch["mu_grid"]).reshape(-1),
                ],
                axis=-1,
            )
        )

        sched_t_np = np.ascontiguousarray(batch["schedule_t"], dtype=np.float64)
        self.K = int(sched_t_np.shape[0])
        self.schedule_t_dev = put(sched_t_np)
        dt_seg_np = np.diff(sched_t_np)
        inv_dt_np = np.where(dt_seg_np > 0.0, 1.0 / np.maximum(dt_seg_np, 1e-30), 0.0)
        self.inv_dt_sched_dev = put(inv_dt_np)

        inlet_sched = (
            batch["m_in_sched"] if self.bc_mode == "neumann_flow" else batch["P_in_sched"]
        )
        # Shape (B, 4, K) so `jax.vmap` maps cleanly over leading axis 0!
        bc_b4k = np.stack(
            [
                inlet_sched,
                batch["m_out_sched"],
                batch["T_in_sched"],
                batch["T_out_sched"],
            ],
            axis=1,
        )
        self.bc_sched_dev = put(bc_b4k)

        P_init_f64 = np.asarray(batch["P_init"], dtype=np.float64)
        p0_np = P_init_f64 - self.p_ref_f64 if self.use_gauge_state else P_init_f64
        self.p0_dev = put(p0_np)
        self.m0_dev = put(batch["m_init"])

    def _build_batched_rhs_and_bc(self) -> Tuple[Any, Any]:
        j_dtype = self.jnp_dtype
        c = lambda val: jnp.asarray(val, dtype=j_dtype)

        nP = self.nP
        nT = self.nT
        K = self.K
        use_gauge = self.use_gauge_state
        bc_mode = self.bc_mode

        P_min = c(self.P_min_f)
        P_max = c(self.P_min_f + (nP - 1) * self.dP_f)
        inv_dP = c(1.0 / self.dP_f)
        p_shift_minus_pmin = c(self.p_ref_f64 - self.P_min_f)
        p_gauge_min = c(self.P_min_f - self.p_ref_f64)
        p_gauge_max = c((self.P_min_f + (nP - 1) * self.dP_f) - self.p_ref_f64)
        p_ref_c = c(self.p_ref_f64)

        T_min = c(self.T_min_f)
        T_max = c(self.T_min_f + (nT - 1) * self.dT_f)
        inv_dT = c(1.0 / self.dT_f)

        area = c(self.area_f)
        diameter = c(self.diameter_f)
        inv_L_seg = c(self.area_f / self.dx_f)
        w_nodes_np = np.ones(self.N, dtype=np.float64)
        if self.N >= 2:
            w_nodes_np[0] = 0.5
            w_nodes_np[-1] = 0.5
        kc_V_nodes = jnp.asarray(
            self.kc_f * (w_nodes_np * (self.area_f * self.dx_f)),
            dtype=j_dtype,
        )
        fric_coeff = c(
            self.dx_f / (2.0 * self.diameter_f * self.area_f * self.area_f)
        )
        haaland_term1 = c((self.eps_D_f / 3.7) ** 1.11)

        schedule_t = self.schedule_t_dev
        inv_dt_sched = self.inv_dt_sched_dev
        f_shape = self.f_shape_dev
        g_dz = self.g_dz_dev
        drho_flat = self.drho_flat_dev
        rho_mu_flat = self.rho_mu_flat_dev

        def _eval_bc_single(t_scalar: Any, bc_4k: Any) -> Any:
            t_c = jnp.clip(t_scalar, schedule_t[0], schedule_t[-1])
            idx = jnp.clip(
                jnp.searchsorted(schedule_t, t_c, side="right") - 1, 0, K - 2
            )
            t0 = schedule_t[idx]
            alpha = jnp.clip((t_c - t0) * inv_dt_sched[idx], c(0.0), c(1.0))
            y0 = bc_4k[:, idx]
            y1 = bc_4k[:, idx + 1]
            return y0 + alpha * (y1 - y0)

        def _pvt_coords_1d(p_1d: Any, t_1d: Any) -> Tuple[Any, Any, Any]:
            if use_gauge:
                p_c = jnp.clip(p_1d, p_gauge_min, p_gauge_max)
                p_fl = jnp.clip(
                    (p_c + p_shift_minus_pmin) * inv_dP, c(0.0), c(float(nP - 1))
                )
            else:
                p_c = jnp.clip(p_1d, P_min, P_max)
                p_fl = jnp.clip((p_c - P_min) * inv_dP, c(0.0), c(float(nP - 1)))
            t_c = jnp.clip(t_1d, T_min, T_max)
            t_fl = jnp.clip((t_c - T_min) * inv_dT, c(0.0), c(float(nT - 1)))

            p_idx = jnp.clip(jnp.floor(p_fl).astype(jnp.int32), 0, nP - 2)
            t_idx = jnp.clip(jnp.floor(t_fl).astype(jnp.int32), 0, nT - 2)
            u = jnp.clip(p_fl - p_idx.astype(j_dtype), c(0.0), c(1.0))
            v = jnp.clip(t_fl - t_idx.astype(j_dtype), c(0.0), c(1.0))
            idx00 = p_idx * jnp.int32(nT) + t_idx
            return idx00, u, v

        def _rhs_single(
            t_scalar: Any, p_1d: Any, m_1d: Any, bc_4k: Any
        ) -> Tuple[Any, Any]:
            one = c(1.0)
            zero = c(0.0)
            half = c(0.5)

            bc_vals = _eval_bc_single(t_scalar, bc_4k)
            bc_in = bc_vals[0]
            m_out = bc_vals[1]
            T_in = bc_vals[2]
            T_out = bc_vals[3]

            if bc_mode == "dirichlet_p_in":
                p_in_val = bc_in - p_ref_c if use_gauge else bc_in
                p_eff = jnp.concatenate([p_in_val[None], p_1d[1:]], axis=0)
            else:
                p_eff = p_1d

            T_nodes = T_in + (T_out - T_in) * f_shape

            idx_n, u_n, v_n = _pvt_coords_1d(p_eff, T_nodes)
            drho_dp = (
                (one - u_n) * (one - v_n) * drho_flat[idx_n]
                + u_n * (one - v_n) * drho_flat[idx_n + jnp.int32(nT)]
                + (one - u_n) * v_n * drho_flat[idx_n + jnp.int32(1)]
                + u_n * v_n * drho_flat[idx_n + jnp.int32(nT + 1)]
            )
            drho_safe = jnp.where(
                jnp.isfinite(drho_dp) & (drho_dp > zero), drho_dp, c(1.0e-10)
            )
            cap = kc_V_nodes * drho_safe

            if bc_mode == "neumann_flow":
                inflow = jnp.concatenate([bc_in[None], m_1d], axis=0)
                outflow = jnp.concatenate([m_1d, m_out[None]], axis=0)
                dp_dt = (inflow - outflow) / cap
            else:
                dp_int = (m_1d[:-1] - m_1d[1:]) / cap[1:-1]
                dp_end = ((m_1d[-1] - m_out) / cap[-1])[None]
                dp_dt = jnp.concatenate([zero[None], dp_int, dp_end], axis=0)

            p_seg = half * (p_eff[:-1] + p_eff[1:])
            T_seg = half * (T_nodes[:-1] + T_nodes[1:])
            idx_s, u_s, v_s = _pvt_coords_1d(p_seg, T_seg)
            w00 = ((one - u_s) * (one - v_s))[..., None]
            w10 = (u_s * (one - v_s))[..., None]
            w01 = ((one - u_s) * v_s)[..., None]
            w11 = (u_s * v_s)[..., None]
            rm_seg = (
                w00 * rho_mu_flat[idx_s]
                + w10 * rho_mu_flat[idx_s + jnp.int32(nT)]
                + w01 * rho_mu_flat[idx_s + jnp.int32(1)]
                + w11 * rho_mu_flat[idx_s + jnp.int32(nT + 1)]
            )
            rho_seg = rm_seg[..., 0]
            mu_seg = rm_seg[..., 1]

            valid_rho = jnp.isfinite(rho_seg) & (rho_seg > zero)
            valid_mu = jnp.isfinite(mu_seg) & (mu_seg > zero)
            valid_prop = valid_rho & valid_mu
            rho_s = jnp.where(valid_rho, rho_seg, one)
            mu_s = jnp.where(valid_mu, mu_seg, one)

            vel = m_1d / (rho_s * area)
            re_raw = jnp.abs(rho_s * vel * diameter / mu_s)
            valid_re = valid_prop & jnp.isfinite(re_raw) & (re_raw >= c(1.0e-3))
            re_safe = jnp.maximum(jnp.where(valid_re, re_raw, one), c(1.0e-3))
            f_lam = c(64.0) / re_safe
            f_inv_sqrt = c(-1.8) * jnp.log10(
                haaland_term1 + c(6.9) / re_safe + c(1.0e-30)
            )
            f_turb = one / (f_inv_sqrt * f_inv_sqrt)
            f_seg = jnp.where(
                valid_re, jnp.where(re_raw < c(2300.0), f_lam, f_turb), zero
            )

            dp_seg = p_eff[:-1] - p_eff[1:]
            fric_term = (f_seg * fric_coeff / rho_s) * m_1d * jnp.abs(m_1d)
            grav_term = rho_s * g_dz
            dm_dt = jnp.where(
                valid_rho, inv_L_seg * (dp_seg - fric_term - grav_term), zero
            )
            return dp_dt, dm_dt

        batched_rhs = jax.vmap(_rhs_single, in_axes=(None, 0, 0, 0))
        batched_bc = jax.vmap(_eval_bc_single, in_axes=(None, 0))
        return batched_rhs, batched_bc

    def solve(
        self,
        integrator: str = "rk4",
        dt: Optional[float] = 5.0,
        rtol: float = 1e-4,
        atol: float = 1e-6,
        max_step: float = 14.0,
        warmup: bool = True,
    ) -> Dict[str, Any]:
        integ = integrator.lower()
        if integ not in ("rk4", "rk45"):
            raise ValueError(f"Unsupported integrator {integrator!r}; expected 'rk4' or 'rk45'.")

        j_dtype = self.jnp_dtype
        c = lambda val: jnp.asarray(val, dtype=j_dtype)
        dt_eff = _resolve_rk4_dt(dt, self.dx_f, self.kc_f)
        batched_rhs, batched_bc = self._build_batched_rhs_and_bc()
        bc_sched_dev = self.bc_sched_dev
        bc_mode = self.bc_mode
        use_gauge = self.use_gauge_state
        p_ref_c = c(self.p_ref_f64)

        t_starts_np = self.t_eval_np[:-1]
        dt_ivs_np = np.diff(self.t_eval_np)
        n_intervals = int(dt_ivs_np.shape[0])

        t_starts_dev = jax.device_put(
            jnp.asarray(t_starts_np, dtype=j_dtype), self.device
        )
        dt_ivs_dev = jax.device_put(
            jnp.asarray(dt_ivs_np, dtype=j_dtype), self.device
        )

        if integ == "rk4":
            max_iv = float(np.max(dt_ivs_np))
            n_substeps = max(1, int(math.ceil((max_iv - 1.0e-12) / dt_eff)))

            def _scan_rk4_all(p_init: Any, m_init: Any, t_starts: Any, dt_ivs: Any) -> Tuple[Any, Any]:
                half = c(0.5)
                two = c(2.0)
                inv_six = c(1.0 / 6.0)
                n_sub_c = c(float(n_substeps))

                def _interval_body(
                    carry: Tuple[Any, Any], iv_pair: Tuple[Any, Any]
                ) -> Tuple[Tuple[Any, Any], Tuple[Any, Any]]:
                    p_c, m_c = carry
                    t_s, dt_iv = iv_pair
                    h = dt_iv / n_sub_c
                    half_h = half * h
                    h_six = h * inv_six

                    def _substep_body(sub_idx: Any, state_pm: Tuple[Any, Any]) -> Tuple[Any, Any]:
                        p_s, m_s = state_pm
                        t_curr = t_s + sub_idx.astype(j_dtype) * h
                        k1_p, k1_m = batched_rhs(t_curr, p_s, m_s, bc_sched_dev)
                        k2_p, k2_m = batched_rhs(
                            t_curr + half_h,
                            p_s + half_h * k1_p,
                            m_s + half_h * k1_m,
                            bc_sched_dev,
                        )
                        k3_p, k3_m = batched_rhs(
                            t_curr + half_h,
                            p_s + half_h * k2_p,
                            m_s + half_h * k2_m,
                            bc_sched_dev,
                        )
                        k4_p, k4_m = batched_rhs(
                            t_curr + h,
                            p_s + h * k3_p,
                            m_s + h * k3_m,
                            bc_sched_dev,
                        )
                        p_n = p_s + h_six * (k1_p + two * k2_p + two * k3_p + k4_p)
                        m_n = m_s + h_six * (k1_m + two * k2_m + two * k3_m + k4_m)
                        if bc_mode == "dirichlet_p_in":
                            bc_end = batched_bc(t_curr + h, bc_sched_dev)[:, 0]
                            p_in_v = bc_end - p_ref_c if use_gauge else bc_end
                            p_n = jnp.concatenate([p_in_v[:, None], p_n[:, 1:]], axis=1)
                        return (p_n, m_n)

                    p_end, m_end = jax.lax.fori_loop(
                        0, n_substeps, _substep_body, (p_c, m_c)
                    )
                    return (p_end, m_end), (p_end, m_end)

                _, (P_seq, m_seq) = jax.lax.scan(
                    _interval_body, (p_init, m_init), (t_starts, dt_ivs)
                )
                P_all = jnp.swapaxes(
                    jnp.concatenate([p_init[None, ...], P_seq], axis=0), 0, 1
                )
                m_all = jnp.swapaxes(
                    jnp.concatenate([m_init[None, ...], m_seq], axis=0), 0, 1
                )
                return P_all, m_all

            jit_fn = jax.jit(_scan_rk4_all)
            compile_warmup_s = 0.0
            if warmup:
                tw0 = time.perf_counter()
                compiled_exec = jit_fn.lower(
                    self.p0_dev, self.m0_dev, t_starts_dev, dt_ivs_dev
                ).compile()
                compile_warmup_s = time.perf_counter() - tw0
            else:
                compiled_exec = jit_fn

            ts0 = time.perf_counter()
            P_dev, m_dev = compiled_exec(
                self.p0_dev, self.m0_dev, t_starts_dev, dt_ivs_dev
            )
            P_dev.block_until_ready()
            m_dev.block_until_ready()
            solve_wall_s = time.perf_counter() - ts0

            n_steps = n_intervals * n_substeps
            n_fev = 4 * n_steps
            n_rej = 0

        else:
            # Adaptive lockstep Dormand-Prince RK45 fused inside lax.scan + lax.while_loop
            t_ends_dev = jax.device_put(
                jnp.asarray(self.t_eval_np[1:], dtype=j_dtype), self.device
            )
            h_init_f = _resolve_initial_rk45_step(
                max_step=max_step,
                dx=self.dx_f,
                kc_multiplier=self.kc_f,
                dt_out=self.dt_out,
            )
            dim_state = float(2 * self.N - 1)
            max_while_iters = max(2048, int(200 * (self.dt_out / max(1.0e-3, min(1.0, h_init_f)))))

            def _scan_rk45_all(
                p_init: Any, m_init: Any, t_starts: Any, t_ends: Any
            ) -> Tuple[Any, Any, Any, Any, Any]:
                a21 = c(_DP_A21)
                a31, a32 = c(_DP_A31), c(_DP_A32)
                a41, a42, a43 = c(_DP_A41), c(_DP_A42), c(_DP_A43)
                a51, a52, a53, a54 = (
                    c(_DP_A51),
                    c(_DP_A52),
                    c(_DP_A53),
                    c(_DP_A54),
                )
                a61, a62, a63, a64, a65 = (
                    c(_DP_A61),
                    c(_DP_A62),
                    c(_DP_A63),
                    c(_DP_A64),
                    c(_DP_A65),
                )
                b1, b3, b4, b5, b6 = (
                    c(_DP_B1),
                    c(_DP_B3),
                    c(_DP_B4),
                    c(_DP_B5),
                    c(_DP_B6),
                )
                e1, e3, e4, e5, e6, e7 = (
                    c(_DP_E1),
                    c(_DP_E3),
                    c(_DP_E4),
                    c(_DP_E5),
                    c(_DP_E6),
                    c(_DP_E7),
                )
                c2, c3, c4, c5 = c(_DP_C2), c(_DP_C3), c(_DP_C4), c(_DP_C5)
                h_min_c = c(1.0e-4)
                max_step_c = c(float(max_step))
                t_eps = c(1.0e-5 if self.dtype_name == "float32" else 1.0e-10)
                rtol_c = c(float(rtol))
                atol_c = c(float(atol))
                dim_c = c(dim_state)

                k1_p0, k1_m0 = batched_rhs(t_starts[0], p_init, m_init, bc_sched_dev)
                init_carry = (
                    p_init,
                    m_init,
                    k1_p0,
                    k1_m0,
                    c(h_init_f),
                    jnp.int32(0),
                    jnp.int32(0),
                    jnp.int32(1),
                )

                def _interval_rk45(carry: Any, iv_bounds: Tuple[Any, Any]) -> Tuple[Any, Tuple[Any, Any]]:
                    p0_iv, m0_iv, k1p_iv, k1m_iv, h_iv, n_acc0, n_rej0, n_fev0 = carry
                    t_s, t_target = iv_bounds

                    def _cond_fn(wc: Any) -> Any:
                        t_w = wc[0]
                        it_w = wc[9]
                        return (t_w < t_target - t_eps) & (
                            it_w < jnp.int32(max_while_iters)
                        )

                    def _body_fn(wc: Any) -> Any:
                        t_w, p_w, m_w, k1_p, k1_m, h_prop_w, n_acc, n_rej, n_fev, it_w = wc
                        rem = t_target - t_w
                        clipped = h_prop_w >= rem
                        h = jnp.where(clipped, rem, h_prop_w)

                        k2_p, k2_m = batched_rhs(
                            t_w + c2 * h,
                            p_w + h * a21 * k1_p,
                            m_w + h * a21 * k1_m,
                            bc_sched_dev,
                        )
                        k3_p, k3_m = batched_rhs(
                            t_w + c3 * h,
                            p_w + h * (a31 * k1_p + a32 * k2_p),
                            m_w + h * (a31 * k1_m + a32 * k2_m),
                            bc_sched_dev,
                        )
                        k4_p, k4_m = batched_rhs(
                            t_w + c4 * h,
                            p_w + h * (a41 * k1_p + a42 * k2_p + a43 * k3_p),
                            m_w + h * (a41 * k1_m + a42 * k2_m + a43 * k3_m),
                            bc_sched_dev,
                        )
                        k5_p, k5_m = batched_rhs(
                            t_w + c5 * h,
                            p_w
                            + h
                            * (a51 * k1_p + a52 * k2_p + a53 * k3_p + a54 * k4_p),
                            m_w
                            + h
                            * (a51 * k1_m + a52 * k2_m + a53 * k3_m + a54 * k4_m),
                            bc_sched_dev,
                        )
                        k6_p, k6_m = batched_rhs(
                            t_w + h,
                            p_w
                            + h
                            * (
                                a61 * k1_p
                                + a62 * k2_p
                                + a63 * k3_p
                                + a64 * k4_p
                                + a65 * k5_p
                            ),
                            m_w
                            + h
                            * (
                                a61 * k1_m
                                + a62 * k2_m
                                + a63 * k3_m
                                + a64 * k4_m
                                + a65 * k5_m
                            ),
                            bc_sched_dev,
                        )

                        p_try = p_w + h * (
                            b1 * k1_p + b3 * k3_p + b4 * k4_p + b5 * k5_p + b6 * k6_p
                        )
                        m_try = m_w + h * (
                            b1 * k1_m + b3 * k3_m + b4 * k4_m + b5 * k5_m + b6 * k6_m
                        )
                        t_cand = jnp.where(clipped, t_target, t_w + h)
                        if bc_mode == "dirichlet_p_in":
                            bc_end = batched_bc(t_cand, bc_sched_dev)[:, 0]
                            p_in_v = bc_end - p_ref_c if use_gauge else bc_end
                            p_try = jnp.concatenate(
                                [p_in_v[:, None], p_try[:, 1:]], axis=1
                            )

                        k7_p, k7_m = batched_rhs(t_cand, p_try, m_try, bc_sched_dev)

                        err_p = h * (
                            e1 * k1_p
                            + e3 * k3_p
                            + e4 * k4_p
                            + e5 * k5_p
                            + e6 * k6_p
                            + e7 * k7_p
                        )
                        err_m = h * (
                            e1 * k1_m
                            + e3 * k3_m
                            + e4 * k4_m
                            + e5 * k5_m
                            + e6 * k6_m
                            + e7 * k7_m
                        )

                        if use_gauge:
                            p_mag = jnp.maximum(
                                jnp.abs(p_w + p_ref_c), jnp.abs(p_try + p_ref_c)
                            )
                        else:
                            p_mag = jnp.maximum(jnp.abs(p_w), jnp.abs(p_try))
                        m_mag = jnp.maximum(jnp.abs(m_w), jnp.abs(m_try))

                        sc_p = atol_c + rtol_c * p_mag
                        sc_m = atol_c + rtol_c * m_mag
                        err_sq_b = (
                            jnp.sum((err_p / sc_p) ** 2, axis=1)
                            + jnp.sum((err_m / sc_m) ** 2, axis=1)
                        ) / dim_c
                        err_norm = jnp.sqrt(jnp.max(err_sq_b))

                        accept = (err_norm <= c(1.0)) | (h <= h_min_c)
                        safe_err = jnp.maximum(err_norm, c(1.0e-16))
                        raw_fac = jnp.where(
                            err_norm > c(0.0),
                            c(0.9) * (safe_err ** c(-0.2)),
                            c(5.0),
                        )
                        fac_acc = jnp.clip(raw_fac, c(0.2), c(5.0))
                        fac_rej = jnp.clip(raw_fac, c(0.2), c(0.5))

                        h_acc = jnp.minimum(
                            max_step_c,
                            jnp.where(
                                clipped,
                                jnp.maximum(h_prop_w, h * fac_acc),
                                jnp.maximum(h_min_c, h * fac_acc),
                            ),
                        )
                        h_rej = jnp.maximum(h_min_c, h * fac_rej)

                        t_out = jnp.where(accept, t_cand, t_w)
                        p_out = jnp.where(accept, p_try, p_w)
                        m_out = jnp.where(accept, m_try, m_w)
                        k1p_out = jnp.where(accept, k7_p, k1_p)
                        k1m_out = jnp.where(accept, k7_m, k1_m)
                        h_out = jnp.where(accept, h_acc, h_rej)
                        n_acc_out = n_acc + jnp.where(
                            accept, jnp.int32(1), jnp.int32(0)
                        )
                        n_rej_out = n_rej + jnp.where(
                            accept, jnp.int32(0), jnp.int32(1)
                        )
                        return (
                            t_out,
                            p_out,
                            m_out,
                            k1p_out,
                            k1m_out,
                            h_out,
                            n_acc_out,
                            n_rej_out,
                            n_fev + jnp.int32(6),
                            it_w + jnp.int32(1),
                        )

                    wc0 = (
                        t_s,
                        p0_iv,
                        m0_iv,
                        k1p_iv,
                        k1m_iv,
                        h_iv,
                        n_acc0,
                        n_rej0,
                        n_fev0,
                        jnp.int32(0),
                    )
                    wc_end = jax.lax.while_loop(_cond_fn, _body_fn, wc0)
                    _, p_e, m_e, k1p_e, k1m_e, h_e, n_acc_e, n_rej_e, n_fev_e, _ = wc_end
                    next_carry = (
                        p_e,
                        m_e,
                        k1p_e,
                        k1m_e,
                        h_e,
                        n_acc_e,
                        n_rej_e,
                        n_fev_e,
                    )
                    return next_carry, (p_e, m_e)

                final_carry, (P_seq, m_seq) = jax.lax.scan(
                    _interval_rk45, init_carry, (t_starts, t_ends)
                )
                P_all = jnp.swapaxes(
                    jnp.concatenate([p_init[None, ...], P_seq], axis=0), 0, 1
                )
                m_all = jnp.swapaxes(
                    jnp.concatenate([m_init[None, ...], m_seq], axis=0), 0, 1
                )
                return P_all, m_all, final_carry[5], final_carry[6], final_carry[7]

            jit_fn = jax.jit(_scan_rk45_all)
            compile_warmup_s = 0.0
            if warmup:
                tw0 = time.perf_counter()
                compiled_exec = jit_fn.lower(
                    self.p0_dev, self.m0_dev, t_starts_dev, t_ends_dev
                ).compile()
                compile_warmup_s = time.perf_counter() - tw0
            else:
                compiled_exec = jit_fn

            ts0 = time.perf_counter()
            P_dev, m_dev, n_acc_d, n_rej_d, n_fev_d = compiled_exec(
                self.p0_dev, self.m0_dev, t_starts_dev, t_ends_dev
            )
            P_dev.block_until_ready()
            m_dev.block_until_ready()
            solve_wall_s = time.perf_counter() - ts0

            n_steps = int(n_acc_d)
            n_rej = int(n_rej_d)
            n_fev = int(n_fev_d)

        P_f64 = np.asarray(P_dev, dtype=np.float64)
        if self.use_gauge_state:
            P_f64 = P_f64 + self.p_ref_f64
        m_f64 = np.asarray(m_dev, dtype=np.float64)

        return _format_result_dict(
            backend=f"jax_{self.platform_name}",
            integrator=integ,
            dtype=self.dtype_name,
            use_gauge_state=self.use_gauge_state,
            p_ref_f64=self.p_ref_f64,
            B=self.B,
            N=self.N,
            t_end=self.t_end,
            t_eval=self.t_eval_np,
            P_f64=P_f64,
            m_f64=m_f64,
            solve_wall_s=solve_wall_s,
            compile_warmup_s=compile_warmup_s,
            n_steps=n_steps,
            n_rhs_evals=n_fev,
            n_rejected=n_rej,
            dt_effective=dt_eff if integ == "rk4" else float(max_step),
        )


# ==============================================================================
# 7. Unified Dispatcher `solve_batched`
# ==============================================================================


def _format_result_dict(
    backend: str,
    integrator: str,
    dtype: str,
    use_gauge_state: bool,
    p_ref_f64: float,
    B: int,
    N: int,
    t_end: float,
    t_eval: np.ndarray,
    P_f64: np.ndarray,
    m_f64: np.ndarray,
    solve_wall_s: float,
    compile_warmup_s: float,
    n_steps: int,
    n_rhs_evals: int,
    n_rejected: int,
    dt_effective: float,
) -> Dict[str, Any]:
    wall_safe = max(float(solve_wall_s), 1.0e-12)
    sim_hours = float(B) * (float(t_end) / 3600.0)
    gauge_tag = "_gauge" if use_gauge_state else ""
    return {
        "method": f"{backend}_{integrator}_{dtype}{gauge_tag}",
        "backend": backend,
        "integrator": integrator,
        "dtype": dtype,
        "use_gauge_state": bool(use_gauge_state),
        "p_ref_Pa": float(p_ref_f64),
        "batch_size": int(B),
        "n_nodes": int(N),
        "dt_effective": float(dt_effective),
        "times": np.ascontiguousarray(t_eval, dtype=np.float64),
        "P": np.ascontiguousarray(P_f64, dtype=np.float64),
        "m": np.ascontiguousarray(m_f64, dtype=np.float64),
        "solve_wall_s": float(solve_wall_s),
        "compile_warmup_s": float(compile_warmup_s),
        "total_wall_s": float(compile_warmup_s + solve_wall_s),
        "n_steps": int(n_steps),
        "n_rhs_evals": int(n_rhs_evals),
        "total_batch_rhs_evals": int(B * n_rhs_evals),
        "n_rejected": int(n_rejected),
        "scenarios_per_sec": float(B) / wall_safe,
        "sim_hours_per_sec": sim_hours / wall_safe,
    }


def solve_batched(
    batch_dict: Dict[str, Any] | BenchmarkCase,
    backend: str = "numpy_batched",
    integrator: str = "rk4",
    dt: Optional[float] = 5.0,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_step: float = 14.0,
    dtype: str = "float64",
    use_gauge_state: bool = False,
    warmup: bool = True,
    p_ref: float = P_REF_GAUGE_PA,
    bc_mode: str = "auto",
) -> Dict[str, Any]:
    """
    Unified entrypoint for batched `(B, N)` transient PDE integration across
    NumPy, PyTorch (`cpu` / `cuda` / `torch.compile`), and JAX (`vmap` + `lax.scan`).

    Args:
        batch_dict: Output of `build_benchmark_batch(...)`, `case_to_batch(...)`,
            or a single `BenchmarkCase` (automatically wrapped as `B = 1`).
        backend: One of `"numpy_batched"`, `"torch_cpu"`, `"torch_cpu_compiled"`,
            `"torch_cuda"`, `"torch_cuda_compiled"`, `"jax_cpu"`, `"jax_gpu"`.
        integrator: `"rk4"` (fixed/CFL-safe step) or `"rk45"` (lockstep adaptive
            Dormand-Prince 5(4)).
        dt: Step size `[s]` for `"rk4"` (`None` selects CFL-safe step automatically).
        rtol: Relative error tolerance for `"rk45"`.
        atol: Absolute error tolerance for `"rk45"`.
        max_step: Maximum adaptive step `[s]` for `"rk45"`.
        dtype: `"float64"` or `"float32"`.
        use_gauge_state: When `True`, evolves `dP_gauge = P - p_ref` to eliminate
            `float32` mantissa truncation around `7.0e6 Pa`.
        warmup: When `True`, runs a short warmup / compilation pass and reports
            `compile_warmup_s` separately from `solve_wall_s`.
        p_ref: Gauge reference pressure `[Pa]` (default `6.5e6 Pa`).
        bc_mode: `"auto"` (uses `"neumann_flow"` matching `engine/transient_kernels.py`
            when `m_in_sched` is present, else `"dirichlet_p_in"`), `"neumann_flow"`,
            or `"dirichlet_p_in"`.

    Returns:
        Dictionary containing `"P"` `(B, T_out, N)`, `"m"` `(B, T_out, N-1)`,
        `"times"` `(T_out,)`, `"solve_wall_s"`, `"compile_warmup_s"`, `"n_steps"`,
        `"n_rhs_evals"`, `"n_rejected"`, `"scenarios_per_sec"`, and `"sim_hours_per_sec"`.
    """
    b_name = backend.strip().lower()
    if b_name == "numpy_batched":
        solver: Any = NumpyBatchedSolver(
            batch_dict,
            dtype=dtype,
            use_gauge_state=use_gauge_state,
            p_ref=p_ref,
            bc_mode=bc_mode,
        )
    elif b_name in ("torch_cpu", "torch_cpu_compiled", "torch_cuda", "torch_cuda_compiled"):
        dev = "cuda" if "cuda" in b_name else "cpu"
        comp = b_name.endswith("_compiled")
        solver = TorchBatchedSolver(
            batch_dict,
            device=dev,
            compiled=comp,
            dtype=dtype,
            use_gauge_state=use_gauge_state,
            p_ref=p_ref,
            bc_mode=bc_mode,
        )
    elif b_name in ("jax_cpu", "jax_gpu"):
        plat = "gpu" if b_name == "jax_gpu" else "cpu"
        solver = JaxBatchedSolver(
            batch_dict,
            platform_name=plat,
            dtype=dtype,
            use_gauge_state=use_gauge_state,
            p_ref=p_ref,
            bc_mode=bc_mode,
        )
    else:
        raise ValueError(
            f"Unknown backend {backend!r}. Expected one of {SUPPORTED_BACKENDS}."
        )

    return solver.solve(
        integrator=integrator,
        dt=dt,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        warmup=warmup,
    )


__all__ = [
    "CUPY_AVAILABLE",
    "JAX_AVAILABLE",
    "NUMBA_AVAILABLE",
    "P_REF_GAUGE_PA",
    "SUPPORTED_BACKENDS",
    "TORCH_AVAILABLE",
    "JaxBatchedSolver",
    "NumpyBatchedSolver",
    "TorchBatchedSolver",
    "fused_bilinear_pvt_batch",
    "get_compute_environment",
    "haaland_friction_batch",
    "interp_schedule_batch",
    "list_available_gpu_backends",
    "solve_batched",
]

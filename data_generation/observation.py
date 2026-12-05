"""Virtual SCADA observation operator H(x) and strict observability allowlist (SPEC-DG-V4.1 §7.1, Gate C.2).

Enforces trajectory-first observation corruption prior to window slicing:
- Historical observable channels (`X_hist`, shape L_H x 6):
    [P_in, m_in_obs, T_in, P_out, m_out, T_out]
  corrupted continuously from t=0..240h using per-scenario `rng_obs` with inlet meter
  drift `eps_drift`, Gaussian station noise, and stateful outlet temperature DCS
  exception-reporting deadband (`delta_T_out = 0.43 K`).
- Future scheduled controls (`U_fut`, shape L_F x 4):
    [m_in_sched_fut, T_in_sched_fut, m_out_sched_fut, T_out_sched_fut]
  strictly free of future random noise and future deadband plateaus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import re
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple, Union

import numpy as np


class ObservabilityLeakageError(ValueError):
    """Raised when an unmeasured physical state leaks into SCADA-observable model inputs."""


ALLOWED_MODEL_INPUT_KEYS: FrozenSet[str] = frozenset({"X_hist", "P_0_ends", "U_fut"})

ALLOWED_X_HIST_CHANNELS: Tuple[str, ...] = (
    "P_in",
    "m_in_obs",
    "T_in",
    "P_out",
    "m_out",
    "T_out",
)

ALLOWED_P_0_ENDS_CHANNELS: Tuple[str, ...] = ("P_in_t0", "P_out_t0")

ALLOWED_U_FUT_CHANNELS: Tuple[str, ...] = (
    "m_in_sched_fut",
    "T_in_sched_fut",
    "m_out_sched_fut",
    "T_out_sched_fut",
)

FORBIDDEN_UNMEASURED_KEYS: FrozenSet[str] = frozenset(
    {
        "linepack_kg",
        "m0_eos",
        "m_in_true",
        "alpha_eps",
        "k_c",
        "eps_drift_kg_s",
        "lhs_eps_drift_prior_kg_s",
        "linepack_eos_kg",
        "linepack_baro_kg",
        "linepack_flow_kg",
        "m_steady_ref_kg",
        "recovery_95_flag",
        "P_node_bar",
        "F_seg_kg_s",
        "T_node_K",
        "P_ends_fut",
        "mode_dP_bar",
        "m_in_inst_kg_s",
        "m_out_inst_kg_s",
        "m_in_quad_kg_s",
        "m_out_quad_kg_s",
        "T_in_inst_K",
        "T_out_inst_K",
        "T_in_quad_K",
        "T_out_quad_K",
        "P_in_quad_bar",
        "P_out_quad_bar",
    }
)

_FORBIDDEN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^P_node_\d+$"),
    re.compile(r"^F_seg_\d+$"),
    re.compile(r"^delta_F_seg_\d+$"),
    re.compile(r"^T_node_\d+$"),
    re.compile(r"^mode_psi_\d+$"),
)


def is_forbidden_unmeasured_key(key: str) -> bool:
    """Return True if *key* names an unmeasured internal/latent pipeline state."""
    key_str = str(key)
    if key_str in FORBIDDEN_UNMEASURED_KEYS:
        return True
    return any(pat.match(key_str) is not None for pat in _FORBIDDEN_PATTERNS)


def validate_model_input_keys(input_keys: Iterable[str]) -> None:
    """Validate that model forward input tensor keys are strictly SCADA-observable (Gate C.2)."""
    keys_list = [str(k) for k in input_keys]
    bad = [
        k
        for k in keys_list
        if (k not in ALLOWED_MODEL_INPUT_KEYS) or is_forbidden_unmeasured_key(k)
    ]
    if bad:
        raise ObservabilityLeakageError(
            f"Unmeasured or non-allowlisted model input key(s) detected: {sorted(set(bad))}. "
            f"Allowed model input keys: {sorted(ALLOWED_MODEL_INPUT_KEYS)}."
        )


def validate_x_hist_channels(channel_names: Iterable[str]) -> None:
    """Validate that `X_hist` channel names contain strictly SCADA-observable channels."""
    channels_list = [str(c) for c in channel_names]
    allowed = set(ALLOWED_X_HIST_CHANNELS)
    bad = [
        c
        for c in channels_list
        if (c not in allowed) or is_forbidden_unmeasured_key(c)
    ]
    if bad:
        raise ObservabilityLeakageError(
            f"Unmeasured or non-allowlisted X_hist channel(s) detected: {sorted(set(bad))}. "
            f"Allowed X_hist channels: {list(ALLOWED_X_HIST_CHANNELS)}."
        )


def validate_observability_allowlist(
    inputs: Union[Mapping[str, Any], Iterable[str]],
    *,
    x_hist_channels: Optional[Iterable[str]] = None,
) -> None:
    """Gate C.2 strict SCADA-observability allowlist validator.

    Accepts either:
    - A mapping of model input tensors (e.g. ``{"X_hist": ..., "P_0_ends": ..., "U_fut": ...}``).
      If ``inputs["X_hist"]`` is itself a channel mapping, its keys are also checked
      against ``ALLOWED_X_HIST_CHANNELS``.
    - An iterable of string keys (validated against ``ALLOWED_MODEL_INPUT_KEYS``, or
      ``ALLOWED_X_HIST_CHANNELS`` when all valid entries are channel names).
    """
    if isinstance(inputs, Mapping):
        validate_model_input_keys(inputs.keys())
        x_hist_val = inputs.get("X_hist")
        if isinstance(x_hist_val, Mapping):
            validate_x_hist_channels(x_hist_val.keys())
        if x_hist_channels is not None:
            validate_x_hist_channels(x_hist_channels)
        return

    items = [str(x) for x in inputs]
    if x_hist_channels is not None:
        validate_x_hist_channels(x_hist_channels)

    # Disambiguate channel-name lists vs top-level tensor-key lists.
    has_channel_token = any(x in ALLOWED_X_HIST_CHANNELS for x in items)
    has_tensor_token = any(x in ALLOWED_MODEL_INPUT_KEYS for x in items)
    if has_channel_token and not has_tensor_token:
        validate_x_hist_channels(items)
    else:
        validate_model_input_keys(items)


@dataclass(frozen=True)
class VirtualSCADAConfig:
    """Configuration for the trajectory-first Virtual SCADA observation operator H(x)."""

    trajectory_first_order: bool = True
    apply_inlet_drift: bool = True
    u_fut_meter_frame: bool = True
    sigma_p_bar: float = 0.03
    sigma_m_kg_s: float = 0.25
    sigma_T_K: float = 0.08
    enable_outlet_T_deadband: bool = True
    outlet_T_deadband_K: float = 0.43

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]]) -> "VirtualSCADAConfig":
        if not cfg:
            return cls()
        return cls(
            trajectory_first_order=bool(cfg.get("trajectory_first_order", True)),
            apply_inlet_drift=bool(cfg.get("apply_inlet_drift", True)),
            u_fut_meter_frame=bool(cfg.get("u_fut_meter_frame", True)),
            sigma_p_bar=float(cfg.get("sigma_p_bar", 0.03)),
            sigma_m_kg_s=float(cfg.get("sigma_m_kg_s", 0.25)),
            sigma_T_K=float(cfg.get("sigma_T_K", 0.08)),
            enable_outlet_T_deadband=bool(cfg.get("enable_outlet_T_deadband", True)),
            outlet_T_deadband_K=float(cfg.get("outlet_T_deadband_K", 0.43)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def derive_scenario_seed_hex(
    master_seed: Union[int, bytes, str],
    campaign_id: str,
    sobol_idx: int,
) -> str:
    """Derive deterministic 128-bit scenario seed hex per SPEC-DG-V4.1 §4.3."""
    if isinstance(master_seed, bytes):
        key = master_seed
    elif isinstance(master_seed, int):
        key = str(master_seed).encode("utf-8")
    else:
        key = str(master_seed).encode("utf-8")
    msg = f"{campaign_id}:s{int(sobol_idx):06d}".encode("utf-8")
    digest = hmac.new(key, msg, hashlib.sha256).digest()
    return digest[:16].hex()


def derive_rng_obs_from_seed_hex(seed_hex: str) -> np.random.Generator:
    """Reconstruct the independent Phase-2 `rng_obs` child stream from 128-bit `seed_hex`."""
    entropy = int(str(seed_hex).strip(), 16)
    ss = np.random.SeedSequence(entropy)
    children = ss.spawn(3)
    return np.random.default_rng(children[1])


def derive_rng_obs(
    *,
    seed_hex: Optional[str] = None,
    master_seed: Optional[Union[int, bytes, str]] = None,
    campaign_id: Optional[str] = None,
    sobol_idx: Optional[int] = None,
    scenario_id: Optional[str] = None,
) -> np.random.Generator:
    """Resolve deterministic `rng_obs` from `seed_hex` or hierarchical campaign coordinates."""
    if seed_hex:
        return derive_rng_obs_from_seed_hex(seed_hex)
    if master_seed is not None and campaign_id is not None and sobol_idx is not None:
        return derive_rng_obs_from_seed_hex(
            derive_scenario_seed_hex(master_seed, campaign_id, sobol_idx)
        )
    fallback_key = str(master_seed if master_seed is not None else 20261204).encode("utf-8")
    fallback_msg = f"{campaign_id or 'default'}:{scenario_id or 's000000'}".encode("utf-8")
    digest = hmac.new(fallback_key, fallback_msg, hashlib.sha256).digest()
    return derive_rng_obs_from_seed_hex(digest[:16].hex())


def apply_outlet_temperature_deadband(
    T_out_tilde: np.ndarray,
    deadband_K: float = 0.43,
) -> np.ndarray:
    """Apply stateful DCS exception-reporting deadband continuously over 0..240h (§7.1).

    Initializes `T_out_obs[0] = T_out_tilde[0]` and updates at step `m >= 1` iff
    `|T_out_tilde[m] - T_out_obs[m - 1]| >= deadband_K`.
    """
    arr = np.asarray(T_out_tilde, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D temperature array, got shape {arr.shape}")
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    db = float(deadband_K)
    if db <= 0.0:
        out[:] = arr
        return out
    last = float(arr[0])
    out[0] = last
    for m in range(1, n):
        val = float(arr[m])
        if abs(val - last) >= db:
            last = val
        out[m] = last
    return out


def apply_virtual_scada(
    traj: Mapping[str, np.ndarray],
    eps_drift_kg_s: float,
    rng_obs: np.random.Generator,
    config: Optional[VirtualSCADAConfig] = None,
) -> Dict[str, Any]:
    """Apply trajectory-first Virtual SCADA operator H(x) continuously from t=0 to t=240h.

    Parameters
    ----------
    traj : Mapping[str, np.ndarray]
        Coarsened trajectory at target cadence dt containing clean physical arrays:
        `P_in_bar`, `P_out_bar`, `m_in_quad_kg_s`, `m_out_quad_kg_s`,
        `T_in_quad_K`, `T_out_quad_K`.
    eps_drift_kg_s : float
        Per-scenario secular inlet flowmeter bias [kg/s] (metadata in Phase 1).
    rng_obs : np.random.Generator
        Independent Phase-2 observation RNG stream.
    config : VirtualSCADAConfig, optional
        Virtual SCADA noise, drift, deadband, and frame settings.

    Returns
    -------
    dict
        Contains:
        - ``X_obs_full``: float64 array of shape ``(M, 6)`` with columns
          ``[P_in, m_in_obs, T_in, P_out, m_out, T_out]``
        - ``U_sched_full``: float64 array of shape ``(M, 4)`` with clean scheduled controls
          ``[m_in_sched_fut, T_in_sched_fut, m_out_sched_fut, T_out_sched_fut]``
          (zero random noise, zero deadband)
        - ``T_out_tilde``: float64 array of shape ``(M,)`` pre-deadband noisy outlet temperature
        - ``x_hist_channels``: tuple of channel names matching ``ALLOWED_X_HIST_CHANNELS``
        - ``u_fut_channels``: tuple of channel names matching ``ALLOWED_U_FUT_CHANNELS``
    """
    cfg = config if config is not None else VirtualSCADAConfig()
    if not cfg.trajectory_first_order:
        raise ValueError(
            "SPEC-DG-V4.1 §7.1 requires trajectory_first_order=True so DCS deadbands "
            "act continuously across window boundaries."
        )

    P_in = np.asarray(traj["P_in_bar"], dtype=np.float64)
    P_out = np.asarray(traj["P_out_bar"], dtype=np.float64)
    m_in_quad = np.asarray(traj["m_in_quad_kg_s"], dtype=np.float64)
    m_out_quad = np.asarray(traj["m_out_quad_kg_s"], dtype=np.float64)
    T_in_quad = np.asarray(traj["T_in_quad_K"], dtype=np.float64)
    T_out_quad = np.asarray(traj["T_out_quad_K"], dtype=np.float64)

    n = P_in.shape[0]
    for name, arr in (
        ("P_out_bar", P_out),
        ("m_in_quad_kg_s", m_in_quad),
        ("m_out_quad_kg_s", m_out_quad),
        ("T_in_quad_K", T_in_quad),
        ("T_out_quad_K", T_out_quad),
    ):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(
                f"Channel {name!r} has shape {arr.shape}; expected 1-D length {n}."
            )

    # Draw independent white Gaussian sensor noise streams solely from rng_obs (strictly
    # decoupled from trajectory values so future trajectory perturbations never alter past draws).
    eta_P_in = (
        rng_obs.normal(0.0, cfg.sigma_p_bar, size=n)
        if cfg.sigma_p_bar > 0.0
        else np.zeros(n, dtype=np.float64)
    )
    eta_m_in = (
        rng_obs.normal(0.0, cfg.sigma_m_kg_s, size=n)
        if cfg.sigma_m_kg_s > 0.0
        else np.zeros(n, dtype=np.float64)
    )
    eta_T_in = (
        rng_obs.normal(0.0, cfg.sigma_T_K, size=n)
        if cfg.sigma_T_K > 0.0
        else np.zeros(n, dtype=np.float64)
    )
    eta_P_out = (
        rng_obs.normal(0.0, cfg.sigma_p_bar, size=n)
        if cfg.sigma_p_bar > 0.0
        else np.zeros(n, dtype=np.float64)
    )
    eta_m_out = (
        rng_obs.normal(0.0, cfg.sigma_m_kg_s, size=n)
        if cfg.sigma_m_kg_s > 0.0
        else np.zeros(n, dtype=np.float64)
    )
    eta_T_out = (
        rng_obs.normal(0.0, cfg.sigma_T_K, size=n)
        if cfg.sigma_T_K > 0.0
        else np.zeros(n, dtype=np.float64)
    )

    drift_obs = float(eps_drift_kg_s) if cfg.apply_inlet_drift else 0.0
    drift_sched = (
        float(eps_drift_kg_s)
        if (cfg.apply_inlet_drift and cfg.u_fut_meter_frame)
        else 0.0
    )

    P_in_obs = P_in + eta_P_in
    m_in_obs = m_in_quad + drift_obs + eta_m_in
    T_in_obs = T_in_quad + eta_T_in
    P_out_obs = P_out + eta_P_out
    m_out_obs = m_out_quad + eta_m_out
    T_out_tilde = T_out_quad + eta_T_out

    if cfg.enable_outlet_T_deadband:
        T_out_obs = apply_outlet_temperature_deadband(T_out_tilde, cfg.outlet_T_deadband_K)
    else:
        T_out_obs = T_out_tilde.copy()

    X_obs_full = np.column_stack(
        (P_in_obs, m_in_obs, T_in_obs, P_out_obs, m_out_obs, T_out_obs)
    )

    # Clean exogenous scheduled controls: zero random noise and zero deadbands.
    U_sched_full = np.column_stack(
        (
            m_in_quad + drift_sched,
            T_in_quad,
            m_out_quad,
            T_out_quad,
        )
    )

    validate_x_hist_channels(ALLOWED_X_HIST_CHANNELS)

    return {
        "X_obs_full": X_obs_full,
        "U_sched_full": U_sched_full,
        "T_out_tilde": T_out_tilde,
        "x_hist_channels": ALLOWED_X_HIST_CHANNELS,
        "u_fut_channels": ALLOWED_U_FUT_CHANNELS,
    }

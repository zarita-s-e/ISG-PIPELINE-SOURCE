"""
SPEC-DG-V4.1 Section 4: Power-of-2 Scrambled Sobol Design, Conditional Steady
Feasibility (7D Calibration Hypercube Omega), Hierarchical HMAC-SHA256 Seeding,
and Stratified 70/15/15 Partitioning.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import io
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml
from numba import njit
from scipy.optimize import brentq
from scipy.stats import qmc

from engine.data_structures import (
    DataFilesConfig,
    FluidConfig,
    OperatingConditions,
    PipelineConfig,
)
from engine.friction import (
    DEFAULT_FALLBACK_VISCOSITY_PA_S,
    haaland_friction_factor,
)
from engine.properties import (
    bilinear_interp_2d_uniform,
    create_property_functions_from_npz,
    load_elevation_profile,
    temperature_profile,
)
from engine.transient_kernels import compute_node_volumes

# ---------------------------------------------------------------------------
# Canonical Constants & Stratum Vocabularies (SPEC-DG-V4.1 §§3-5, 10.1)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PVT_PATH = (
    REPO_ROOT
    / "lookup_tables"
    / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
)
DEFAULT_ELEVATION_PATH = REPO_ROOT / "data" / "elevation_profile.csv"

PIPELINE_LENGTH_M: float = 450_085.0
PIPELINE_DIAMETER_M: float = 1.2192
PIPELINE_ROUGHNESS_M: float = 7.47e-5
DEFAULT_N_NODES: int = 40
DEFAULT_T_IN_NOMINAL_K: float = 319.15
DEFAULT_T_OUT_NOMINAL_K: float = 291.01
DEFAULT_M_NOM_TONNES: float = 26777.2
DEFAULT_GRAVITY_M_S2: float = 9.80665

ACTIVE_EVENT_FAMILIES: Tuple[str, ...] = (
    "step_change",
    "ramp_transition",
    "packing_unpacking",
    "maintenance_intervention",
    "compressor_trip_recovery",
    "diurnal_demand_swing",
)

HISTORY_PATTERNS: Tuple[str, ...] = (
    "dynamic_ramp",
    "dynamic_oscillation",
)

PILOT_HISTORY_PATTERNS: Tuple[str, ...] = (
    "dynamic_oscillation",
)

THERMAL_REGIMES: Tuple[str, ...] = ("cold", "nominal", "warm")

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")

OMEGA_DIM_NAMES: Tuple[str, ...] = (
    "alpha_eps",
    "k_c",
    "lhs_eps_drift_prior_kg_s",
    "p_anchor_bar",
    "m_ss_kg_s",
    "dT_season_K",
    "alpha_T_diurnal",
)


# ---------------------------------------------------------------------------
# Configuration & ScenarioSpec Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OmegaBounds:
    """7D calibration hypercube Omega bounds (SPEC-DG-V4.1 §4.1)."""

    alpha_eps: Tuple[float, float] = (0.60, 1.60)
    k_c: Tuple[float, float] = (0.80, 1.15)
    lhs_eps_drift_prior_kg_s: Tuple[float, float] = (-1.50, 3.00)
    p_anchor_node: str = "inlet"
    p_anchor_bar: Tuple[float, float] = (48.0, 72.0)
    m_ss_bounds_kg_s: Tuple[float, float] = (45.0, 135.0)
    p_out_steady_floor_bar: float = 38.0
    dT_season_K: Tuple[float, float] = (-8.0, 8.0)
    alpha_T_diurnal: Tuple[float, float] = (0.70, 1.30)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OmegaBounds":
        sec = data.get("omega_sobol", data)
        return cls(
            alpha_eps=(float(sec["alpha_eps"][0]), float(sec["alpha_eps"][1])),
            k_c=(float(sec["k_c"][0]), float(sec["k_c"][1])),
            lhs_eps_drift_prior_kg_s=(
                float(sec["lhs_eps_drift_prior_kg_s"][0]),
                float(sec["lhs_eps_drift_prior_kg_s"][1]),
            ),
            p_anchor_node=str(sec.get("p_anchor_node", "inlet")),
            p_anchor_bar=(float(sec["p_anchor_bar"][0]), float(sec["p_anchor_bar"][1])),
            m_ss_bounds_kg_s=(
                float(sec["m_ss_bounds_kg_s"][0]),
                float(sec["m_ss_bounds_kg_s"][1]),
            ),
            p_out_steady_floor_bar=float(sec.get("p_out_steady_floor_bar", 38.0)),
            dT_season_K=(float(sec["dT_season_K"][0]), float(sec["dT_season_K"][1])),
            alpha_T_diurnal=(
                float(sec["alpha_T_diurnal"][0]),
                float(sec["alpha_T_diurnal"][1]),
            ),
        )


@dataclass
class ScenarioSpec:
    """
    Picklable scenario specification contract shared across WS-1, WS-2, WS-3, and WS-4.

    All pressures in ScenarioSpec are in bar (absolute) = Pa / 1e5, temperatures in K,
    mass flows in kg/s, durations in hours (or seconds where suffixed `_s`).
    """

    # Identity & deterministic hierarchical seeding (§4.3)
    scenario_id: str
    campaign_id: str
    sobol_idx: int
    seed_hex: str
    seed_int: int

    # 7D Calibration Hypercube Omega coordinates (§4.1)
    alpha_eps: float
    k_c: float
    lhs_eps_drift_prior_kg_s: float  # Phase-1 metadata only (engine runs at drift=0)
    p_anchor_bar: float              # Initial inlet pressure P_0(0) [bar abs]
    m_ss_kg_s: float                 # Initial steady mass flow [kg/s]
    dT_season_K: float               # Seasonal temperature baseline shift [K]
    alpha_T_diurnal: float           # Diurnal cycle amplitude scale [-]

    # Pre-checked steady-state equilibrium reference
    m_max_feasible_kg_s: float
    p_out_steady_bar: float
    m_steady_est_kg: float
    T_in_base_K: float
    T_out_base_K: float

    # Stratification & split assignment (§4.2 & §5.1)
    event_family: str
    history_pattern: str
    thermal_regime: str
    stratum_key: str
    is_steady_prefix: bool
    split: str

    # Engine v4 execution settings (§3 & §10.1)
    total_duration_h: float = 240.0
    steady_prefix_h: float = 48.0
    base_cadence_s: int = 900
    n_nodes: int = DEFAULT_N_NODES
    thermal_mode: str = "pchip_instant"
    capacitance_policy: str = "inlet"

    # OOD pack & custom boundary overrides (§5.2)
    is_ood: bool = False
    ood_pack_name: str = ""
    event_params: Dict[str, Any] = field(default_factory=dict)
    custom_flow_waveform: Optional[Any] = None

    @property
    def event_type(self) -> str:
        """Alias required by WS-1 FIX-01 exhaustive match/case dispatch."""
        return self.event_family

    def spawn_rngs(
        self,
    ) -> Tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
        """Spawn the 3 independent child streams (rng_physics, rng_obs, rng_split)."""
        return spawn_rng_streams(self.seed_int)

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Serialize JSON-safe metadata (excluding callable objects)."""
        d = asdict(self)
        d.pop("custom_flow_waveform", None)
        d["seed_int"] = str(self.seed_int)
        return d


# ---------------------------------------------------------------------------
# Deterministic Hierarchical Seeding (§4.3)
# ---------------------------------------------------------------------------


def derive_scenario_seed(
    master_seed: Union[int, str, bytes],
    campaign_id: str,
    sobol_idx: int,
) -> Tuple[int, str]:
    """
    Derive a deterministic 128-bit scenario seed via:
        HMAC-SHA256(key=master_seed_bytes, msg=f"{campaign_id}:s{sobol_idx:06d}".encode())

    Returns
    -------
    (seed_int, seed_hex)
        128-bit unsigned integer (big-endian from digest[:16]) and its 32-char
        lowercase hexadecimal representation (`int(seed_hex, 16) == seed_int`).
    """
    if isinstance(master_seed, bytes):
        key_bytes = master_seed
    else:
        key_bytes = str(master_seed).encode("utf-8")

    msg = f"{campaign_id}:s{int(sobol_idx):06d}".encode("utf-8")
    digest = hmac.new(key=key_bytes, msg=msg, digestmod=hashlib.sha256).digest()
    first_128 = digest[:16]
    seed_hex = first_128.hex()
    seed_int = int.from_bytes(first_128, byteorder="big")
    return seed_int, seed_hex


def spawn_rng_streams(
    seed_int_or_hex: Union[int, str],
) -> Tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """
    Spawn three cryptographically independent NumPy child RNG streams from a
    128-bit scenario seed: `(rng_physics, rng_obs, rng_split)`.
    """
    seed_int = (
        int(seed_int_or_hex, 16)
        if isinstance(seed_int_or_hex, str)
        else int(seed_int_or_hex)
    )
    seq = np.random.SeedSequence(seed_int)
    child_phys, child_obs, child_split = seq.spawn(3)
    return (
        np.random.default_rng(child_phys),
        np.random.default_rng(child_obs),
        np.random.default_rng(child_split),
    )


# ---------------------------------------------------------------------------
# Fast Exact Engine v4 Algebraic Steady-State Feasibility Solver (§4.1)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _steady_march_exact_kernel(
    p_in_Pa: float,
    m_try: float,
    T_nodes_ss: np.ndarray,
    dz_array: np.ndarray,
    rho_grid: np.ndarray,
    mu_grid: np.ndarray,
    P_min: float,
    dP: float,
    nP: int,
    T_min: float,
    dT: float,
    nT: int,
    A: float,
    D: float,
    dx: float,
    eps_D: float,
    mu_fallback: float,
    g: float = 9.80665,
) -> np.ndarray:
    """
    Numba-compiled spatial marching kernel reproducing `engine.steady_state.solve_steady_state`
    (`fixed_mass_flow=True`, 4 fixed-point iterations per segment, Haaland friction,
    uniform bilinear PVT lookup) to machine precision while running in ~0.01 ms.
    """
    N = len(T_nodes_ss)
    p_profile = np.empty(N, dtype=np.float64)
    p_profile[0] = p_in_Pa

    if not np.isfinite(m_try) or m_try < 0.0:
        for k in range(N):
            p_profile[k] = np.nan
        return p_profile

    P_buf = np.empty(1, dtype=np.float64)
    T_buf = np.empty(1, dtype=np.float64)
    abs_m = abs(m_try)
    eps_safe = eps_D if (np.isfinite(eps_D) and eps_D > 0.0) else 1e-7
    f_rough_fallback = (1.0 / (-1.8 * np.log10((eps_safe / 3.7) ** 1.11 + 1e-30))) ** 2

    for i in range(1, N):
        p_prev = p_profile[i - 1]
        if not np.isfinite(p_prev) or p_prev <= 0.0:
            for k in range(i, N):
                p_profile[k] = np.nan
            return p_profile

        T_avg = 0.5 * (T_nodes_ss[i - 1] + T_nodes_ss[i])
        dz_i = dz_array[i - 1]
        p_avg_guess = p_prev
        p_current = p_prev

        for _ in range(4):
            P_buf[0] = p_avg_guess
            T_buf[0] = T_avg
            rho_avg = bilinear_interp_2d_uniform(
                P_buf, T_buf, rho_grid, P_min, dP, nP, T_min, dT, nT
            )[0]
            if not np.isfinite(rho_avg) or rho_avg <= 0.0:
                for k in range(i, N):
                    p_profile[k] = np.nan
                return p_profile

            mu_raw = bilinear_interp_2d_uniform(
                P_buf, T_buf, mu_grid, P_min, dP, nP, T_min, dT, nT
            )[0]
            mu_safe = mu_raw if (np.isfinite(mu_raw) and mu_raw > 0.0) else mu_fallback
            Re = abs_m * D / (A * mu_safe)
            f = haaland_friction_factor(Re, eps_D)
            if not np.isfinite(f):
                f = f_rough_fallback

            v = m_try / (rho_avg * A)
            dp_friction = -f / (2.0 * D) * rho_avg * v * v * dx
            dp_gravity = -rho_avg * g * dz_i
            p_current = p_prev + dp_friction + dp_gravity
            p_avg_guess = 0.5 * (p_prev + p_current)

        p_profile[i] = p_current

    return p_profile


class SteadyFeasibilitySolver:
    """
    Cached algebraic steady-state solver backed by `engine/` v4 geometry,
    elevation survey, PCHIP temperature profile, and GERG-2008 PVT lookup table.
    """

    def __init__(
        self,
        *,
        n_nodes: int = DEFAULT_N_NODES,
        length_m: float = PIPELINE_LENGTH_M,
        diameter_m: float = PIPELINE_DIAMETER_M,
        base_roughness_m: float = PIPELINE_ROUGHNESS_M,
        pvt_file: Union[str, Path] = DEFAULT_PVT_PATH,
        elevation_file: Union[str, Path] = DEFAULT_ELEVATION_PATH,
    ) -> None:
        self.n_nodes = int(n_nodes)
        self.length_m = float(length_m)
        self.diameter_m = float(diameter_m)
        self.base_roughness_m = float(base_roughness_m)
        self.pvt_file = Path(pvt_file)
        self.elevation_file = Path(elevation_file)

        self.pipe_cfg = PipelineConfig(
            length=self.length_m,
            diameter=self.diameter_m,
            roughness=self.base_roughness_m,
            elevation_change=0.0,
            n_nodes=self.n_nodes,
        )
        data_files = DataFilesConfig(
            pvt_lookup_file=str(self.pvt_file),
            elevation_file=str(self.elevation_file),
        )
        fluid_cfg = FluidConfig(name="Multi-Component Mixture", viscosity=None)

        with contextlib.redirect_stdout(io.StringIO()):
            self.dz_array = np.ascontiguousarray(
                load_elevation_profile(data_files, self.pipe_cfg), dtype=np.float64
            )
            self.pipe_cfg.dz_array = self.dz_array
            self.rho_func, self.drho_dp_func, self.viscosity_func = (
                create_property_functions_from_npz(data_files, fluid_cfg)
            )

        with np.load(self.pvt_file, allow_pickle=True) as npz:
            P_grid = np.asarray(npz["P_grid"], dtype=np.float64)
            T_grid = np.asarray(npz["T_grid"], dtype=np.float64)
            self.rho_grid = np.ascontiguousarray(npz["rho_grid"], dtype=np.float64)
            self.mu_grid = np.ascontiguousarray(npz["viscosity_grid"], dtype=np.float64)
            self.P_min = float(P_grid[0])
            self.dP = float(P_grid[1] - P_grid[0])
            self.nP = int(len(P_grid))
            self.T_min = float(T_grid[0])
            self.dT = float(T_grid[1] - T_grid[0])
            self.nT = int(len(T_grid))

        self.x_nodes = np.linspace(0.0, self.length_m, self.n_nodes, dtype=np.float64)
        self.node_volumes = np.ascontiguousarray(
            compute_node_volumes(self.pipe_cfg, endpoint_half_volume=True),
            dtype=np.float64,
        )
        self.area = float(self.pipe_cfg.area)
        self.dx = float(self.pipe_cfg.dx)

    def temperature_nodes(self, T_in_K: float, T_out_K: float) -> np.ndarray:
        """Evaluate PCHIP steady temperature profile along the N nodes [K]."""
        return np.ascontiguousarray(
            temperature_profile(self.x_nodes, 0.0, self.length_m, T_in_K, T_out_K),
            dtype=np.float64,
        )

    def march_steady_profile_Pa(
        self,
        p_anchor_bar: float,
        m_ss_kg_s: float,
        alpha_eps: float,
        T_in_K: float,
        T_out_K: float,
    ) -> np.ndarray:
        """
        Compute the exact steady-state nodal pressure profile [Pa] given inlet
        pressure `p_anchor_bar`, steady mass flow `m_ss_kg_s`, roughness multiplier
        `alpha_eps`, and station temperatures `(T_in_K, T_out_K)`.
        """
        T_nodes_ss = self.temperature_nodes(T_in_K, T_out_K)
        eps_D = (self.base_roughness_m * float(alpha_eps)) / self.diameter_m
        return _steady_march_exact_kernel(
            float(p_anchor_bar) * 1.0e5,
            float(m_ss_kg_s),
            T_nodes_ss,
            self.dz_array,
            self.rho_grid,
            self.mu_grid,
            self.P_min,
            self.dP,
            self.nP,
            self.T_min,
            self.dT,
            self.nT,
            self.area,
            self.diameter_m,
            self.dx,
            eps_D,
            DEFAULT_FALLBACK_VISCOSITY_PA_S,
            DEFAULT_GRAVITY_M_S2,
        )

    def steady_outlet_pressure_bar(
        self,
        p_anchor_bar: float,
        m_ss_kg_s: float,
        alpha_eps: float,
        T_in_K: float,
        T_out_K: float,
    ) -> float:
        """Return steady outlet pressure P_{N-1}^{steady} [bar] (or NaN if choked)."""
        prof = self.march_steady_profile_Pa(
            p_anchor_bar, m_ss_kg_s, alpha_eps, T_in_K, T_out_K
        )
        if not np.all(np.isfinite(prof)):
            return float("nan")
        return float(prof[-1] * 1.0e-5)

    def compute_steady_linepack_kg(
        self,
        p_profile_Pa: np.ndarray,
        T_in_K: float,
        T_out_K: float,
        k_c: float = 1.0,
    ) -> float:
        """Compute exact half-cell GERG-2008 steady inventory M_steady(s) [kg]."""
        T_nodes_ss = self.temperature_nodes(T_in_K, T_out_K)
        rho_nodes = np.asarray(self.rho_func(p_profile_Pa, T_nodes_ss), dtype=np.float64)
        return float(k_c) * float(np.sum(self.node_volumes * rho_nodes))

    def compute_m_max(
        self,
        p_anchor_bar: float,
        alpha_eps: float,
        T_in_K: float,
        T_out_K: float,
        *,
        m_min_kg_s: float = 45.0,
        m_cap_kg_s: float = 135.0,
        p_out_floor_bar: float = 38.0,
    ) -> float:
        """
        Compute conditional steady-feasibility upper bound:
            m_upper = min(m_cap_kg_s, m_max)
        where m_max solves P_{39}^{steady}(p_anchor_bar, m_max, alpha_eps, T_0) = p_out_floor_bar
        via `scipy.optimize.brentq` on `[m_min_kg_s, m_cap_kg_s]`.
        """
        T_nodes_ss = self.temperature_nodes(T_in_K, T_out_K)
        eps_D = (self.base_roughness_m * float(alpha_eps)) / self.diameter_m
        p_in_Pa = float(p_anchor_bar) * 1.0e5
        # Tiny 1e-5 bar margin guarantees strict P_39 >= p_out_floor_bar under float64 rounding
        target_bar = float(p_out_floor_bar) + 1.0e-5

        def _residual(m_try: float) -> float:
            prof = _steady_march_exact_kernel(
                p_in_Pa,
                float(m_try),
                T_nodes_ss,
                self.dz_array,
                self.rho_grid,
                self.mu_grid,
                self.P_min,
                self.dP,
                self.nP,
                self.T_min,
                self.dT,
                self.nT,
                self.area,
                self.diameter_m,
                self.dx,
                eps_D,
                DEFAULT_FALLBACK_VISCOSITY_PA_S,
                DEFAULT_GRAVITY_M_S2,
            )
            if not np.all(np.isfinite(prof)) or prof[-1] <= 0.0:
                return -target_bar
            return float(prof[-1] * 1.0e-5) - target_bar

        r_high = _residual(m_cap_kg_s)
        if r_high >= 0.0:
            return float(m_cap_kg_s)

        r_low = _residual(m_min_kg_s)
        if r_low <= 0.0:
            return float(m_min_kg_s)

        m_root = float(
            brentq(_residual, float(m_min_kg_s), float(m_cap_kg_s), xtol=1e-9, rtol=1e-9)
        )
        return min(float(m_cap_kg_s), max(float(m_min_kg_s), m_root))


@lru_cache(maxsize=4)
def get_steady_feasibility_solver(
    n_nodes: int = DEFAULT_N_NODES,
    pvt_file: str = str(DEFAULT_PVT_PATH),
    elevation_file: str = str(DEFAULT_ELEVATION_PATH),
) -> SteadyFeasibilitySolver:
    """Process-cached singleton `SteadyFeasibilitySolver`."""
    return SteadyFeasibilitySolver(
        n_nodes=n_nodes,
        pvt_file=pvt_file,
        elevation_file=elevation_file,
    )


# ---------------------------------------------------------------------------
# Power-of-2 Scrambled Sobol Sampler (§4.1)
# ---------------------------------------------------------------------------


def sample_sobol_unit_hypercube(
    sobol_exponent_m: int,
    master_seed: int,
    *,
    sobol_cursor: int = 0,
    dim: int = 7,
) -> np.ndarray:
    """
    Draw exactly `2**sobol_exponent_m` points in `[0, 1)^dim` from a scrambled
    Sobol sequence (`scipy.stats.qmc.Sobol(d=dim, scramble=True)`), supporting
    monotone additive campaigns via `fast_forward(sobol_cursor)` with zero QMC
    balance warnings.
    """
    if not isinstance(sobol_exponent_m, (int, np.integer)) or sobol_exponent_m < 0:
        raise ValueError(
            f"sobol_exponent_m must be a non-negative integer, got {sobol_exponent_m!r}"
        )
    if sobol_cursor < 0:
        raise ValueError(f"sobol_cursor must be >= 0, got {sobol_cursor!r}")

    n_cand = 1 << int(sobol_exponent_m)
    assert n_cand == 2 ** int(sobol_exponent_m) and (n_cand & (n_cand - 1) == 0)

    sampler = qmc.Sobol(d=int(dim), scramble=True, seed=int(master_seed))
    if sobol_cursor > 0:
        sampler.fast_forward(int(sobol_cursor))

    total_n = int(sobol_cursor) + n_cand
    if (total_n & (total_n - 1)) == 0:
        u = sampler.random_base2(m=int(sobol_exponent_m))
    else:
        u = sampler.random(n=n_cand)

    return np.ascontiguousarray(u, dtype=np.float64)


def classify_thermal_regime(
    dT_season_K: float, dT_bounds: Tuple[float, float] = (-8.0, 8.0)
) -> str:
    """Map seasonal temperature offset onto equal-width tertiles: cold | nominal | warm."""
    lo, hi = float(dT_bounds[0]), float(dT_bounds[1])
    span = hi - lo
    t1 = lo + span / 3.0
    t2 = lo + 2.0 * span / 3.0
    if dT_season_K < t1:
        return "cold"
    if dT_season_K > t2:
        return "warm"
    return "nominal"


def _assign_stratified_splits_and_strata(
    n_cand: int,
    thermal_regimes: Sequence[str],
    split_rngs: Sequence[np.random.Generator],
    *,
    event_families: Sequence[str] = ACTIVE_EVENT_FAMILIES,
    history_patterns: Optional[Sequence[str]] = None,
    steady_prefix_fraction_min: float = 0.35,
    target_steady_prefix_fraction: float = 0.40,
    split_ratios: Mapping[str, float] = None,
) -> Tuple[List[str], List[str], List[str], List[bool], List[str]]:
    """
    Assign `(event_family, history_pattern, stratum_key, is_steady_prefix, split)`
    deterministically using the independent per-scenario `rng_split` streams:

    1. Choose history-pattern granularity adaptively so every stratum has
       sufficient membership for exact 70/15/15 splitting AND clean ~40%
       `is_steady_prefix` share without small-cell ceiling inflation:
       - `n_cand >= 256` (e.g. production 2048): 6 families x 2 history x 3 thermal = 36 strata
       - `n_cand < 256` (e.g. pilot 128): 6 families x 1 history x 3 thermal = 18 strata
         (size 7-8 on N=128 -> 3/7..3/8 = 37.5-42.9% steady_prefix in EVERY stratum,
         42.2% overall, guaranteeing Gate B.4 >=10% steady AND >=50% active windows).
    2. Within each `thermal_regime`, rank scenarios by `rng_split.random()` and
       cycle evenly across all `(event_family, history_pattern)` pairs so every
       stratum is balanced and completely uncorrelated with Sobol parity.
    3. Within EVERY `stratum_key`, enforce `is_steady_prefix == True` on at least
       `ceil(steady_prefix_fraction_min * n_stratum)` scenarios.
    4. Within EVERY `stratum_key`, assign `split` in `{"train", "val", "test"}`
       at the `scenario_id` level matching `(0.70, 0.15, 0.15)` via cumulative
       quota rounding so global split ratios match to within +-1 scenario.
    """
    if split_ratios is None:
        split_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    if history_patterns is None:
        history_patterns = HISTORY_PATTERNS if n_cand >= 256 else PILOT_HISTORY_PATTERNS

    r_train = float(split_ratios.get("train", 0.70))
    r_val = float(split_ratios.get("val", split_ratios.get("validation", 0.15)))
    r_test = float(split_ratios.get("test", 0.15))
    r_tot = r_train + r_val + r_test
    r_train, r_val, r_test = r_train / r_tot, r_val / r_tot, r_test / r_tot

    eff_target_steady = max(float(steady_prefix_fraction_min), float(target_steady_prefix_fraction))

    # Draw independent hash-rank keys once per scenario from rng_split
    rank_stratum = np.array([rng.random() for rng in split_rngs], dtype=np.float64)
    rank_steady = np.array([rng.random() for rng in split_rngs], dtype=np.float64)
    rank_split = np.array([rng.random() for rng in split_rngs], dtype=np.float64)

    pairs: List[Tuple[str, str]] = [
        (fam, hist) for fam in event_families for hist in history_patterns
    ]
    n_pairs = len(pairs)

    assigned_family = [""] * n_cand
    assigned_history = [""] * n_cand
    assigned_stratum = [""] * n_cand

    # Step 1: Balanced (event_family, history_pattern) inside each thermal_regime
    regime_groups: Dict[str, List[int]] = {}
    for idx, reg in enumerate(thermal_regimes):
        regime_groups.setdefault(reg, []).append(idx)

    for reg_offset, reg in enumerate(sorted(regime_groups.keys())):
        idxs = sorted(regime_groups[reg], key=lambda i: rank_stratum[i])
        for pos, idx in enumerate(idxs):
            fam, hist = pairs[(pos + reg_offset * 3) % n_pairs]
            assigned_family[idx] = fam
            assigned_history[idx] = hist
            assigned_stratum[idx] = f"{fam}__{hist}__{reg}"

    # Step 2 & 3: Per-stratum steady-prefix guarantee & stratified 70/15/15 split
    strata_groups: Dict[str, List[int]] = {}
    for idx, skey in enumerate(assigned_stratum):
        strata_groups.setdefault(skey, []).append(idx)

    assigned_steady = [False] * n_cand
    assigned_split = ["train"] * n_cand

    # Independent cumulative (70/15/15) quota trackers for steady_prefix vs dynamic pools
    # so train, val, AND test all achieve balanced ~35-45% is_steady_prefix=True without
    # starving val/test of steady-state anchors.
    quota_trackers: Dict[str, Dict[str, List[float]]] = {
        "steady": {"ideal": [0.0, 0.0, 0.0], "actual": [0.0, 0.0, 0.0]},
        "dynamic": {"ideal": [0.0, 0.0, 0.0], "actual": [0.0, 0.0, 0.0]},
    }
    ratios = (r_train, r_val, r_test)
    split_labels = ("train", "val", "test")

    def _assign_subpool_splits(sub_members: List[int], tracker_key: str) -> None:
        n_sub = len(sub_members)
        if n_sub == 0:
            return
        tr = quota_trackers[tracker_key]
        for k in range(3):
            tr["ideal"][k] += ratios[k] * n_sub

        counts = [int(math.floor(ratios[k] * n_sub)) for k in range(3)]
        rem = n_sub - sum(counts)
        while rem > 0:
            deficits = [
                (tr["ideal"][k] - (tr["actual"][k] + counts[k]), k)
                for k in range(3)
            ]
            deficits.sort(key=lambda x: (-x[0], x[1]))
            counts[deficits[0][1]] += 1
            rem -= 1

        for k in range(3):
            tr["actual"][k] += counts[k]

        n_tr, n_va, _ = counts
        for idx in sub_members[:n_tr]:
            assigned_split[idx] = split_labels[0]
        for idx in sub_members[n_tr : n_tr + n_va]:
            assigned_split[idx] = split_labels[1]
        for idx in sub_members[n_tr + n_va :]:
            assigned_split[idx] = split_labels[2]

    for skey in sorted(strata_groups.keys()):
        members = strata_groups[skey]
        n_s = len(members)

        # 2. Enforce >= steady_prefix_fraction_min in EVERY stratum
        min_steady = math.ceil(float(steady_prefix_fraction_min) * n_s - 1e-12)
        target_steady = int(round(eff_target_steady * n_s))
        n_steady = max(min_steady, target_steady)
        if n_s >= 2 and min_steady < n_s:
            n_steady = min(n_steady, n_s - 1)
        else:
            n_steady = min(n_steady, n_s)

        ordered_for_steady = sorted(members, key=lambda i: rank_steady[i])
        for idx in ordered_for_steady[:n_steady]:
            assigned_steady[idx] = True

        # 3. Stratified split allocation independently across steady & dynamic sub-pools
        steady_members = sorted(
            [i for i in members if assigned_steady[i]], key=lambda i: rank_split[i]
        )
        dyn_members = sorted(
            [i for i in members if not assigned_steady[i]], key=lambda i: rank_split[i]
        )
        _assign_subpool_splits(steady_members, "steady")
        _assign_subpool_splits(dyn_members, "dynamic")

    return (
        assigned_family,
        assigned_history,
        assigned_stratum,
        assigned_steady,
        assigned_split,
    )


def map_unit_hypercube_to_omega(
    u_row: np.ndarray,
    bounds: OmegaBounds,
    solver: SteadyFeasibilitySolver,
    *,
    T_in_nominal_K: float = DEFAULT_T_IN_NOMINAL_K,
    T_out_nominal_K: float = DEFAULT_T_OUT_NOMINAL_K,
) -> Dict[str, float]:
    """
    Map a single 7D unit coordinate `u = (u_1, ..., u_7) in [0, 1)^7` onto the
    conditional 7D calibration hypercube Omega (SPEC-DG-V4.1 §4.1).
    """
    u = np.asarray(u_row, dtype=np.float64)
    if u.shape != (7,):
        raise ValueError(f"Expected 7D unit coordinate, got shape {u.shape}")

    alpha_eps = bounds.alpha_eps[0] + u[0] * (bounds.alpha_eps[1] - bounds.alpha_eps[0])
    k_c = bounds.k_c[0] + u[1] * (bounds.k_c[1] - bounds.k_c[0])
    eps_drift = bounds.lhs_eps_drift_prior_kg_s[0] + u[2] * (
        bounds.lhs_eps_drift_prior_kg_s[1] - bounds.lhs_eps_drift_prior_kg_s[0]
    )
    p_anchor_bar = bounds.p_anchor_bar[0] + u[3] * (
        bounds.p_anchor_bar[1] - bounds.p_anchor_bar[0]
    )
    dT_season_K = bounds.dT_season_K[0] + u[5] * (
        bounds.dT_season_K[1] - bounds.dT_season_K[0]
    )
    alpha_T_diurnal = bounds.alpha_T_diurnal[0] + u[6] * (
        bounds.alpha_T_diurnal[1] - bounds.alpha_T_diurnal[0]
    )

    T_in_base_K = float(T_in_nominal_K + dT_season_K)
    T_out_base_K = float(T_out_nominal_K + dT_season_K)

    m_min, m_cap = float(bounds.m_ss_bounds_kg_s[0]), float(bounds.m_ss_bounds_kg_s[1])
    m_upper = solver.compute_m_max(
        p_anchor_bar=p_anchor_bar,
        alpha_eps=alpha_eps,
        T_in_K=T_in_base_K,
        T_out_K=T_out_base_K,
        m_min_kg_s=m_min,
        m_cap_kg_s=m_cap,
        p_out_floor_bar=bounds.p_out_steady_floor_bar,
    )
    m_ss_kg_s = m_min + float(u[4]) * (m_upper - m_min)

    p_prof_Pa = solver.march_steady_profile_Pa(
        p_anchor_bar=p_anchor_bar,
        m_ss_kg_s=m_ss_kg_s,
        alpha_eps=alpha_eps,
        T_in_K=T_in_base_K,
        T_out_K=T_out_base_K,
    )
    p_out_steady_bar = float(p_prof_Pa[-1] * 1.0e-5)
    m_steady_est_kg = solver.compute_steady_linepack_kg(
        p_prof_Pa, T_in_base_K, T_out_base_K, k_c=k_c
    )

    return {
        "alpha_eps": float(alpha_eps),
        "k_c": float(k_c),
        "lhs_eps_drift_prior_kg_s": float(eps_drift),
        "p_anchor_bar": float(p_anchor_bar),
        "m_ss_kg_s": float(m_ss_kg_s),
        "m_max_feasible_kg_s": float(m_upper),
        "p_out_steady_bar": p_out_steady_bar,
        "m_steady_est_kg": m_steady_est_kg,
        "dT_season_K": float(dT_season_K),
        "alpha_T_diurnal": float(alpha_T_diurnal),
        "T_in_base_K": T_in_base_K,
        "T_out_base_K": T_out_base_K,
    }


def sample_sobol_campaign(
    *,
    campaign_id: str,
    sobol_exponent_m: int,
    master_seed: int = 20261204,
    sobol_cursor: int = 0,
    omega_bounds: Optional[OmegaBounds] = None,
    split_ratios: Optional[Mapping[str, float]] = None,
    steady_prefix_fraction_min: float = 0.35,
    target_steady_prefix_fraction: float = 0.40,
    total_duration_h: float = 240.0,
    steady_prefix_h: float = 48.0,
    base_cadence_s: int = 900,
    n_nodes: int = DEFAULT_N_NODES,
    thermal_mode: str = "pchip_instant",
    capacitance_policy: str = "inlet",
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> List[ScenarioSpec]:
    """
    Generate `2**sobol_exponent_m` fully populated, hydraulically feasible
    `ScenarioSpec` instances for a Phase-1 Physics Pool campaign.
    """
    bounds = omega_bounds if omega_bounds is not None else OmegaBounds()
    feas_solver = (
        solver if solver is not None else get_steady_feasibility_solver(n_nodes=n_nodes)
    )

    u_grid = sample_sobol_unit_hypercube(
        sobol_exponent_m=sobol_exponent_m,
        master_seed=master_seed,
        sobol_cursor=sobol_cursor,
        dim=7,
    )
    n_cand = int(u_grid.shape[0])

    mapped_rows: List[Dict[str, float]] = []
    seed_pairs: List[Tuple[int, str]] = []
    split_rngs: List[np.random.Generator] = []
    thermal_regimes: List[str] = []

    for i in range(n_cand):
        sobol_idx = int(sobol_cursor) + i
        seed_int, seed_hex = derive_scenario_seed(master_seed, campaign_id, sobol_idx)
        _, _, rng_split = spawn_rng_streams(seed_int)
        omega = map_unit_hypercube_to_omega(u_grid[i], bounds, feas_solver)

        mapped_rows.append(omega)
        seed_pairs.append((seed_int, seed_hex))
        split_rngs.append(rng_split)
        thermal_regimes.append(
            classify_thermal_regime(omega["dT_season_K"], bounds.dT_season_K)
            if n_cand >= 36
            else "nominal"
        )

    families, histories, strata, steady_flags, splits = (
        _assign_stratified_splits_and_strata(
            n_cand=n_cand,
            thermal_regimes=thermal_regimes,
            split_rngs=split_rngs,
            steady_prefix_fraction_min=steady_prefix_fraction_min,
            target_steady_prefix_fraction=target_steady_prefix_fraction,
            split_ratios=split_ratios,
        )
    )

    specs: List[ScenarioSpec] = []
    for i in range(n_cand):
        sobol_idx = int(sobol_cursor) + i
        seed_int, seed_hex = seed_pairs[i]
        om = mapped_rows[i]
        specs.append(
            ScenarioSpec(
                scenario_id=f"{campaign_id}__s{sobol_idx:06d}",
                campaign_id=campaign_id,
                sobol_idx=sobol_idx,
                seed_hex=seed_hex,
                seed_int=seed_int,
                alpha_eps=om["alpha_eps"],
                k_c=om["k_c"],
                lhs_eps_drift_prior_kg_s=om["lhs_eps_drift_prior_kg_s"],
                p_anchor_bar=om["p_anchor_bar"],
                m_ss_kg_s=om["m_ss_kg_s"],
                dT_season_K=om["dT_season_K"],
                alpha_T_diurnal=om["alpha_T_diurnal"],
                m_max_feasible_kg_s=om["m_max_feasible_kg_s"],
                p_out_steady_bar=om["p_out_steady_bar"],
                m_steady_est_kg=om["m_steady_est_kg"],
                T_in_base_K=om["T_in_base_K"],
                T_out_base_K=om["T_out_base_K"],
                event_family=families[i],
                history_pattern=histories[i],
                thermal_regime=thermal_regimes[i],
                stratum_key=strata[i],
                is_steady_prefix=steady_flags[i],
                split=splits[i],
                total_duration_h=float(total_duration_h),
                steady_prefix_h=float(steady_prefix_h),
                base_cadence_s=int(base_cadence_s),
                n_nodes=int(n_nodes),
                thermal_mode=str(thermal_mode),
                capacitance_policy=str(capacitance_policy),
                is_ood=False,
                ood_pack_name="",
                event_params={},
                custom_flow_waveform=None,
            )
        )

    return specs


def load_v4_1_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a SPEC-DG-V4.1 YAML configuration file (`configs/dg_v4_1_*.yaml`)."""
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in v4.1 config {path}, got {type(data)!r}")
    return data


def sample_campaign_from_config(
    config: Union[str, Path, Mapping[str, Any]],
    *,
    campaign_id_override: Optional[str] = None,
    sobol_cursor: int = 0,
    solver: Optional[SteadyFeasibilitySolver] = None,
) -> List[ScenarioSpec]:
    """Convenience entrypoint building a full Sobol campaign from a v4.1 YAML config."""
    cfg = load_v4_1_config(config) if isinstance(config, (str, Path)) else dict(config)
    pool_cfg = cfg.get("pool", {})
    eng_cfg = cfg.get("engine_v4", {})
    bounds = OmegaBounds.from_dict(cfg)

    return sample_sobol_campaign(
        campaign_id=str(campaign_id_override or pool_cfg.get("campaign_id", "cmp_v4_1")),
        sobol_exponent_m=int(pool_cfg.get("sobol_exponent_m", 7)),
        master_seed=int(pool_cfg.get("master_seed", 20261204)),
        sobol_cursor=int(sobol_cursor),
        omega_bounds=bounds,
        split_ratios=pool_cfg.get("splits", {"train": 0.70, "val": 0.15, "test": 0.15}),
        steady_prefix_fraction_min=float(eng_cfg.get("steady_prefix_fraction_min", 0.35)),
        total_duration_h=float(eng_cfg.get("total_duration_h", 240.0)),
        steady_prefix_h=float(eng_cfg.get("steady_prefix_h", 48.0)),
        base_cadence_s=int(eng_cfg.get("base_cadence_s", 900)),
        n_nodes=int(eng_cfg.get("n_nodes", DEFAULT_N_NODES)),
        thermal_mode=str(eng_cfg.get("thermal_mode", "pchip_instant")),
        capacitance_policy=str(eng_cfg.get("capacitance_policy", "inlet")),
        solver=solver,
    )

"""Pydantic v2 YAML configuration schemas, diff preview & safe atomic saver (SPEC-EDA-V1.0 §3.6).

Matches the real SPEC-DG-V4.1 YAML contracts on disk:
- Phase-1 / full campaign configs: ``configs/dg_v4_1_pilot.yaml``, ``configs/dg_v4_1_prod.yaml``
- Phase-2 projection configs: ``configs/prepare_v4_1_1h_168h.yaml``

Enforces all Section 3.6.2 semantic invariants before saving to disk, locks
``configs/simulation_config.json`` strictly read-only, and guards every write
with :func:`eda_studio.io_layer.assert_path_mutable`.
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

import psutil
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
import yaml

from eda_studio import ImmutableArtifactError
from eda_studio.io_layer import (
    DEFAULT_CONFIGS_DIR,
    PROTECTED_SIM_CONFIG_NAME,
    REPO_ROOT,
    assert_path_mutable,
    check_path_mutability,
    compute_file_sha256,
)

# Canonical Field ODD Operating Points (SPEC-DG-V4.1 Gate B.3 & SPEC-EDA-V1.0 §3.6.2)
ODD_ALPHA_EPS_REF: float = 1.0
ODD_KC_INLET_REF: float = 0.9215
ODD_EPS_DRIFT_REF_KG_S: float = 1.55

SOBOL_EXPONENT_MIN: int = 4
SOBOL_EXPONENT_MAX: int = 15
ESTIMATED_MIB_PER_SCENARIO: float = 0.62
ESTIMATED_SEC_PER_SCENARIO_1CORE: float = 1.16

DEFAULT_TOTAL_DURATION_H: float = 240.0


# ---------------------------------------------------------------------------
# Resource Estimation Helper (Disk Size & Walltime on Physical Cores)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResourceEstimate:
    """Disk and wall-clock estimate for a Phase-1 Sobol campaign."""

    sobol_exponent_m: int
    n_candidates: int
    n_ood: int
    n_total: int
    estimated_disk_mib: float
    estimated_disk_gib: float
    physical_cores: int
    estimated_wall_s: float
    estimated_wall_human: str


def _format_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        return f"{sec:.1f} s"
    if sec < 3600.0:
        return f"{sec / 60.0:.1f} min"
    return f"{sec / 3600.0:.2f} h"


def estimate_campaign_resources(
    sobol_exponent_m: int,
    *,
    ood_counts: Optional[Mapping[str, int]] = None,
    physical_cores: Optional[int] = None,
    mib_per_scenario: float = ESTIMATED_MIB_PER_SCENARIO,
    sec_per_scenario_1core: float = ESTIMATED_SEC_PER_SCENARIO_1CORE,
) -> ResourceEstimate:
    """Estimate disk footprint (``~0.62 MiB * 2^m``) and walltime on physical cores."""
    m = int(sobol_exponent_m)
    if not (SOBOL_EXPONENT_MIN <= m <= SOBOL_EXPONENT_MAX):
        raise ValueError(
            f"sobol_exponent_m must be in [{SOBOL_EXPONENT_MIN}, {SOBOL_EXPONENT_MAX}], got {m}"
        )
    n_cand = 1 << m
    n_ood = sum(max(0, int(v)) for v in (ood_counts or {}).values())
    n_total = n_cand + n_ood
    cores = max(1, int(physical_cores or psutil.cpu_count(logical=False) or 4))
    disk_mib = float(mib_per_scenario) * float(n_total)
    wall_s = (float(sec_per_scenario_1core) * float(n_total)) / float(cores)
    return ResourceEstimate(
        sobol_exponent_m=m,
        n_candidates=n_cand,
        n_ood=n_ood,
        n_total=n_total,
        estimated_disk_mib=round(disk_mib, 2),
        estimated_disk_gib=round(disk_mib / 1024.0, 3),
        physical_cores=cores,
        estimated_wall_s=round(wall_s, 1),
        estimated_wall_human=_format_duration(wall_s),
    )


# ---------------------------------------------------------------------------
# Pydantic v2 Models Matching Real `dg_v4_1_*.yaml` & `prepare_v4_1_*.yaml`
# ---------------------------------------------------------------------------


def _validate_interval(
    bounds: Tuple[float, float],
    name: str,
    *,
    strict_positive: bool = False,
    non_negative: bool = False,
    must_contain_strict: Optional[float] = None,
    contain_label: str = "",
) -> Tuple[float, float]:
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} bounds must be finite numbers, got [{lo}, {hi}].")
    if lo >= hi:
        raise ValueError(f"{name} must satisfy lower < upper, got [{lo}, {hi}].")
    if strict_positive and lo <= 0.0:
        raise ValueError(f"{name} lower bound must be > 0, got {lo}.")
    if non_negative and lo < 0.0:
        raise ValueError(f"{name} lower bound must be >= 0, got {lo}.")
    if must_contain_strict is not None and not (lo < must_contain_strict < hi):
        label = f" ({contain_label})" if contain_label else ""
        raise ValueError(
            f"Gate B.3 ODD containment violation: {name}=[{lo}, {hi}] must strictly "
            f"contain {must_contain_strict}{label} (require {name}[0] < {must_contain_strict} < {name}[1])."
        )
    return (lo, hi)


class SplitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: float = Field(0.70, gt=0.0, lt=1.0)
    val: float = Field(0.15, gt=0.0, lt=1.0)
    test: float = Field(0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_sum_to_one(self) -> "SplitsConfig":
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"pool.splits must sum to 1.0 (got train={self.train} + val={self.val} + test={self.test} = {total:.6f})."
            )
        return self


class PoolSection(BaseModel):
    """Phase-1 ``pool:`` section in ``dg_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    physics_pool_dir: str = Field("data/physics_pool", min_length=1)
    projections_dir: str = Field("data/projections", min_length=1)
    campaign_id: str = Field(..., min_length=1)
    view_id: str = Field(..., min_length=1)
    master_seed: int = Field(20261204, ge=0)
    sobol_exponent_m: int = Field(
        7,
        ge=SOBOL_EXPONENT_MIN,
        le=SOBOL_EXPONENT_MAX,
        description="Power-of-2 Sobol exponent m in [4, 15] -> 2^m candidates.",
    )
    shard_scenarios_per_file: int = Field(64, ge=1, le=4096)
    ood_counts: Dict[str, int] = Field(default_factory=dict)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)

    @field_validator("sobol_exponent_m")
    @classmethod
    def _validate_sobol_m(cls, v: int) -> int:
        if not (SOBOL_EXPONENT_MIN <= int(v) <= SOBOL_EXPONENT_MAX):
            raise ValueError(
                f"sobol_exponent_m must be in [{SOBOL_EXPONENT_MIN}, {SOBOL_EXPONENT_MAX}] "
                f"(exact 2^m power-of-two candidate count), got {v}."
            )
        return int(v)

    @field_validator("ood_counts")
    @classmethod
    def _validate_ood_counts(cls, v: Dict[str, int]) -> Dict[str, int]:
        for k, cnt in v.items():
            if int(cnt) < 0:
                raise ValueError(f"pool.ood_counts[{k!r}] must be >= 0, got {cnt}.")
        return {str(k): int(cnt) for k, cnt in v.items()}

    @property
    def n_candidates(self) -> int:
        return 1 << int(self.sobol_exponent_m)


class PreparePoolSection(BaseModel):
    """Lightweight ``pool:`` section in ``prepare_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    physics_pool_dir: str = Field("data/physics_pool", min_length=1)
    projections_dir: str = Field("data/projections", min_length=1)


class EngineV4Section(BaseModel):
    """``engine_v4:`` section in ``dg_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    n_nodes: int = Field(40, ge=3, le=1000)
    total_duration_h: float = Field(240.0, gt=0.0)
    steady_prefix_h: float = Field(48.0, ge=0.0)
    steady_prefix_fraction_min: float = Field(0.35, ge=0.0, le=1.0)
    base_cadence_s: int = Field(900, gt=0)
    quadrature_order: int = Field(16, ge=1, le=64)
    capacitance_policy: Literal["inlet", "split"] = "inlet"
    thermal_mode: Literal["pchip_instant", "pchip_damped_buried", "isothermal_const"] = (
        "pchip_instant"
    )
    m_nom_tonnes: float = Field(26777.2, gt=0.0)
    recovery_ratio: float = Field(0.95, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_engine_timing(self) -> "EngineV4Section":
        if self.steady_prefix_h >= self.total_duration_h:
            raise ValueError(
                f"engine_v4.steady_prefix_h ({self.steady_prefix_h}) must be < "
                f"total_duration_h ({self.total_duration_h})."
            )
        total_s = round(self.total_duration_h * 3600.0)
        if abs(self.total_duration_h * 3600.0 - total_s) > 1e-6 or (total_s % self.base_cadence_s != 0):
            raise ValueError(
                f"engine_v4.total_duration_h*3600 ({self.total_duration_h * 3600.0} s) must be "
                f"an exact integer multiple of base_cadence_s ({self.base_cadence_s} s)."
            )
        return self


class OmegaSobolSection(BaseModel):
    """``omega_sobol:`` 7D hypercube section enforcing Gate B.3 ODD containment."""

    model_config = ConfigDict(extra="allow")

    sampler: Literal["scrambled_sobol_pow2"] = "scrambled_sobol_pow2"
    alpha_eps: Tuple[float, float] = (0.60, 1.60)
    k_c: Tuple[float, float] = (0.80, 1.15)
    lhs_eps_drift_prior_kg_s: Tuple[float, float] = (-1.50, 3.00)
    p_anchor_node: Literal["inlet", "outlet"] = "inlet"
    p_anchor_bar: Tuple[float, float] = (48.0, 72.0)
    m_ss_bounds_kg_s: Tuple[float, float] = (45.0, 135.0)
    p_out_steady_floor_bar: float = Field(38.0, gt=0.0)
    dT_season_K: Tuple[float, float] = (-8.0, 8.0)
    alpha_T_diurnal: Tuple[float, float] = (0.70, 1.30)

    @field_validator("alpha_eps")
    @classmethod
    def _check_alpha_eps(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(
            v,
            "omega_sobol.alpha_eps",
            strict_positive=True,
            must_contain_strict=ODD_ALPHA_EPS_REF,
            contain_label="nominal roughness alpha_eps=1.0",
        )

    @field_validator("k_c")
    @classmethod
    def _check_k_c(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(
            v,
            "omega_sobol.k_c",
            strict_positive=True,
            must_contain_strict=ODD_KC_INLET_REF,
            contain_label="B4 inlet capacitance k_c=0.9215",
        )

    @field_validator("lhs_eps_drift_prior_kg_s")
    @classmethod
    def _check_drift(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(
            v,
            "omega_sobol.lhs_eps_drift_prior_kg_s",
            must_contain_strict=ODD_EPS_DRIFT_REF_KG_S,
            contain_label="field flowmeter drift +1.55 kg/s",
        )

    @field_validator("p_anchor_bar")
    @classmethod
    def _check_p_anchor(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "omega_sobol.p_anchor_bar", strict_positive=True)

    @field_validator("m_ss_bounds_kg_s")
    @classmethod
    def _check_m_ss(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "omega_sobol.m_ss_bounds_kg_s", strict_positive=True)

    @field_validator("dT_season_K")
    @classmethod
    def _check_dT_season(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "omega_sobol.dT_season_K")

    @field_validator("alpha_T_diurnal")
    @classmethod
    def _check_alpha_T_diurnal(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "omega_sobol.alpha_T_diurnal", non_negative=True)

    @model_validator(mode="after")
    def _check_floor_vs_anchor(self) -> "OmegaSobolSection":
        if self.p_out_steady_floor_bar >= self.p_anchor_bar[1]:
            raise ValueError(
                f"omega_sobol.p_out_steady_floor_bar ({self.p_out_steady_floor_bar}) "
                f"must be < p_anchor_bar[1] ({self.p_anchor_bar[1]})."
            )
        return self


class VirtualSCADASection(BaseModel):
    """``phase2_projection.virtual_scada:`` section."""

    model_config = ConfigDict(extra="allow")

    trajectory_first_order: bool = True
    apply_inlet_drift: bool = True
    u_fut_meter_frame: bool = True
    sigma_p_bar: float = Field(0.03, ge=0.0)
    sigma_m_kg_s: float = Field(0.25, ge=0.0)
    sigma_T_K: float = Field(0.08, ge=0.0)
    enable_outlet_T_deadband: bool = True
    outlet_T_deadband_K: float = Field(0.43, ge=0.0)


class Phase2ProjectionSection(BaseModel):
    """``phase2_projection:`` section shared by ``dg_v4_1_*.yaml`` and ``prepare_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    cadence_s: int = Field(3600, gt=0)
    base_cadence_s: Optional[int] = Field(None, gt=0)
    total_duration_h: Optional[float] = Field(None, gt=0.0)
    lookback_knots_lh: int = Field(13, ge=1)
    forecast_knots_lf: int = Field(168, ge=1)
    stride_train_h: float = Field(6.0, gt=0.0)
    stride_eval_h: float = Field(12.0, gt=0.0)
    modal_basis: Literal["dst_i_orthonormal", "train_pod_svd"] = "dst_i_orthonormal"
    n_interior_modes: int = Field(38, ge=1)
    n_nodes: Optional[int] = Field(None, ge=3)
    n_segments: Optional[int] = Field(None, ge=2)
    shard_target_mb: int = Field(96, ge=1)
    row_group_size: int = Field(512, ge=1)
    zstd_compression_level: int = Field(1, ge=1, le=22)
    steady_state_a_tau_threshold: float = Field(1.0e-12, ge=0.0)
    heavy_transient_a_tau_threshold: float = Field(5.0e-9, gt=0.0)
    virtual_scada: VirtualSCADASection = Field(default_factory=VirtualSCADASection)

    def validate_against_physics(
        self,
        *,
        base_cadence_s: int,
        total_duration_h: float,
        n_nodes: int,
    ) -> None:
        """Enforce Section 3.6.2 cross-field projection invariants."""
        eff_base = int(self.base_cadence_s if self.base_cadence_s is not None else base_cadence_s)
        eff_dur_h = float(self.total_duration_h if self.total_duration_h is not None else total_duration_h)
        eff_nodes = int(self.n_nodes if self.n_nodes is not None else n_nodes)

        if self.cadence_s % eff_base != 0:
            raise ValueError(
                f"Telescoping quadrature violation: phase2_projection.cadence_s ({self.cadence_s} s) "
                f"must be an exact integer multiple of base_cadence_s ({eff_base} s)."
            )

        required_span_s = (self.lookback_knots_lh - 1) * self.cadence_s + self.forecast_knots_lf * self.cadence_s
        max_span_s = eff_dur_h * 3600.0
        if required_span_s > max_span_s + 1e-6:
            raise ValueError(
                f"Horizon overflow violation: (lookback_knots_lh - 1)*cadence_s + forecast_knots_lf*cadence_s = "
                f"({self.lookback_knots_lh} - 1)*{self.cadence_s} + {self.forecast_knots_lf}*{self.cadence_s} = "
                f"{required_span_s / 3600.0:.2f} h exceeds total_duration_h={eff_dur_h:.2f} h ({max_span_s:.0f} s)."
            )

        expected_interior = eff_nodes - 2
        if self.modal_basis == "dst_i_orthonormal" and self.n_interior_modes != expected_interior:
            raise ValueError(
                f"FIX-06 rank-deficiency violation: when modal_basis='dst_i_orthonormal', "
                f"n_interior_modes ({self.n_interior_modes}) MUST equal n_nodes - 2 ({expected_interior})."
            )
        if self.n_interior_modes > expected_interior:
            raise ValueError(
                f"n_interior_modes ({self.n_interior_modes}) cannot exceed n_nodes - 2 ({expected_interior})."
            )

        if self.n_segments is not None and self.n_segments != eff_nodes - 1:
            raise ValueError(
                f"phase2_projection.n_segments ({self.n_segments}) must equal n_nodes - 1 ({eff_nodes - 1})."
            )

        if self.heavy_transient_a_tau_threshold <= self.steady_state_a_tau_threshold:
            raise ValueError(
                "phase2_projection.heavy_transient_a_tau_threshold must be > steady_state_a_tau_threshold."
            )


class QAGatesSection(BaseModel):
    """``qa_gates:`` section for Phase-1 / combined ``dg_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    production_clean_git_required: bool = True
    min_overall_acceptance: float = Field(0.92, gt=0.0, le=1.0)
    min_cell_acceptance: float = Field(0.80, gt=0.0, le=1.0)
    p_bounds_bar: Tuple[float, float] = (10.0, 100.0)
    m_bounds_kg_s: Tuple[float, float] = (-100.0, 200.0)
    max_dp_dt_bar_s: float = Field(0.05, gt=0.0)
    max_dm_dt_kg_s2: float = Field(2.0, gt=0.0)
    max_barotropic_closure_rel: float = Field(0.0005, gt=0.0)
    max_diurnal_breathing_rel: float = Field(0.025, gt=0.0)
    min_active_event_dm_kg_s: float = Field(1.0, ge=0.0)
    max_scaled_mhe_gramian_cond: float = Field(500.0, gt=1.0)
    min_normalized_feature_std: float = Field(1.0e-6, gt=0.0)

    @field_validator("p_bounds_bar")
    @classmethod
    def _check_p_bounds(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "qa_gates.p_bounds_bar", non_negative=True)

    @field_validator("m_bounds_kg_s")
    @classmethod
    def _check_m_bounds(cls, v: Tuple[float, float]) -> Tuple[float, float]:
        return _validate_interval(v, "qa_gates.m_bounds_kg_s")


class PrepareQAGatesSection(BaseModel):
    """Lightweight ``qa_gates:`` section for ``prepare_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    min_normalized_feature_std: float = Field(1.0e-6, gt=0.0)


class DGv41Config(BaseModel):
    """Top-level Pydantic v2 schema for ``configs/dg_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    pool: PoolSection
    engine_v4: EngineV4Section = Field(default_factory=EngineV4Section)
    omega_sobol: OmegaSobolSection = Field(default_factory=OmegaSobolSection)
    phase2_projection: Optional[Phase2ProjectionSection] = None
    qa_gates: QAGatesSection = Field(default_factory=QAGatesSection)

    @model_validator(mode="after")
    def _cross_validate(self) -> "DGv41Config":
        if self.phase2_projection is not None:
            self.phase2_projection.validate_against_physics(
                base_cadence_s=self.engine_v4.base_cadence_s,
                total_duration_h=self.engine_v4.total_duration_h,
                n_nodes=self.engine_v4.n_nodes,
            )
        return self

    def resource_estimate(self, *, physical_cores: Optional[int] = None) -> ResourceEstimate:
        return estimate_campaign_resources(
            self.pool.sobol_exponent_m,
            ood_counts=self.pool.ood_counts,
            physical_cores=physical_cores,
        )


class PrepareV41Config(BaseModel):
    """Top-level Pydantic v2 schema for ``configs/prepare_v4_1_*.yaml``."""

    model_config = ConfigDict(extra="allow")

    pool: PreparePoolSection = Field(default_factory=PreparePoolSection)
    phase2_projection: Phase2ProjectionSection
    qa_gates: PrepareQAGatesSection = Field(default_factory=PrepareQAGatesSection)

    @model_validator(mode="after")
    def _cross_validate(self) -> "PrepareV41Config":
        self.phase2_projection.validate_against_physics(
            base_cadence_s=self.phase2_projection.base_cadence_s or 900,
            total_duration_h=self.phase2_projection.total_duration_h or DEFAULT_TOTAL_DURATION_H,
            n_nodes=self.phase2_projection.n_nodes or 40,
        )
        return self


ConfigModel = Union[DGv41Config, PrepareV41Config]


# ---------------------------------------------------------------------------
# Editable Config Discovery, Validation, Diff Preview & Atomic Safe Save
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigFileEntry:
    """Discovered config file under ``configs/`` with editability status."""

    path: Path
    name: str
    kind: Literal["phase1_dg", "phase2_prepare", "protected_json", "other_yaml"]
    editable: bool
    readonly_reason: str
    sha256: str


def detect_config_kind(raw: Mapping[str, Any]) -> Literal["phase1_dg", "phase2_prepare"]:
    """Infer whether a parsed YAML mapping is a Phase-1 ``dg_v4_1`` or Phase-2 ``prepare_v4_1`` config."""
    keys = set(raw.keys())
    if keys & {"omega_sobol", "engine_v4"} or (
        isinstance(raw.get("pool"), Mapping) and "sobol_exponent_m" in raw["pool"]
    ):
        return "phase1_dg"
    if "phase2_projection" in keys:
        return "phase2_prepare"
    raise ValueError(
        "Unrecognized YAML config structure: expected Phase-1 keys "
        "('pool', 'engine_v4', 'omega_sobol') or Phase-2 key ('phase2_projection')."
    )


def discover_config_files(
    configs_dir: Union[str, Path] = DEFAULT_CONFIGS_DIR,
    *,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> List[ConfigFileEntry]:
    """Discover editable ``configs/*.yaml`` files and read-only locked ``simulation_config.json``."""
    cfg_dir = Path(configs_dir)
    if not cfg_dir.is_dir():
        return []

    entries: List[ConfigFileEntry] = []
    candidates = sorted(
        p for p in cfg_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}
    )

    for p in candidates:
        sha = compute_file_sha256(p)
        mutable, mut_reason = check_path_mutability(p, repo_root=repo_root)

        if p.suffix.lower() == ".json":
            reason = (
                mut_reason
                if not mutable
                else (
                    "Reference JSON solver configurations are locked read-only in Configuration Studio."
                    if p.name == PROTECTED_SIM_CONFIG_NAME
                    else "JSON files are displayed read-only; edit YAML configs instead."
                )
            )
            entries.append(
                ConfigFileEntry(
                    path=p.resolve(),
                    name=p.name,
                    kind="protected_json",
                    editable=False,
                    readonly_reason=reason,
                    sha256=sha,
                )
            )
            continue

        # YAML file
        kind: Literal["phase1_dg", "phase2_prepare", "protected_json", "other_yaml"] = "other_yaml"
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                kind = detect_config_kind(raw)
        except Exception:
            kind = "other_yaml"

        entries.append(
            ConfigFileEntry(
                path=p.resolve(),
                name=p.name,
                kind=kind,
                editable=bool(mutable),
                readonly_reason=mut_reason,
                sha256=sha,
            )
        )

    # Sort editable YAMLs first, then protected JSONs
    order_map = {"phase1_dg": 0, "phase2_prepare": 1, "other_yaml": 2, "protected_json": 3}
    entries.sort(key=lambda e: (order_map.get(e.kind, 9), e.name))
    return entries


def validate_config_dict(
    raw: Mapping[str, Any],
    *,
    kind: Optional[Literal["phase1_dg", "phase2_prepare"]] = None,
) -> ConfigModel:
    """Validate a parsed YAML dict against :class:`DGv41Config` or :class:`PrepareV41Config`."""
    if not isinstance(raw, Mapping):
        raise ValueError("Configuration root must be a YAML mapping (dict).")
    resolved_kind = kind or detect_config_kind(raw)
    if resolved_kind == "phase1_dg":
        return DGv41Config.model_validate(dict(raw))
    if resolved_kind == "phase2_prepare":
        return PrepareV41Config.model_validate(dict(raw))
    raise ValueError(f"Unsupported config kind: {resolved_kind!r}")


def format_validation_errors(exc: Exception) -> List[Dict[str, str]]:
    """Format Pydantic ``ValidationError`` or YAML/ValueError into UI-friendly error dicts."""
    if isinstance(exc, ValidationError):
        formatted: List[Dict[str, str]] = []
        for err in exc.errors():
            loc_str = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
            formatted.append(
                {
                    "loc": loc_str,
                    "msg": str(err.get("msg", "")),
                    "type": str(err.get("type", "validation_error")),
                }
            )
        return formatted
    return [{"loc": "<root>", "msg": str(exc), "type": type(exc).__name__}]


def validate_yaml_text(
    yaml_text: str,
    *,
    kind: Optional[Literal["phase1_dg", "phase2_prepare"]] = None,
) -> Tuple[Optional[ConfigModel], List[Dict[str, str]]]:
    """Parse and validate raw YAML text, returning ``(validated_model, errors)``."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        return None, [{"loc": "<yaml>", "msg": f"YAML syntax error: {exc}", "type": "yaml_error"}]

    if not isinstance(raw, Mapping):
        return None, [
            {"loc": "<root>", "msg": "YAML document must be a top-level mapping.", "type": "type_error"}
        ]

    try:
        model = validate_config_dict(raw, kind=kind)
        return model, []
    except Exception as exc:
        return None, format_validation_errors(exc)


def load_and_validate_yaml(
    path: Union[str, Path],
    *,
    kind: Optional[Literal["phase1_dg", "phase2_prepare"]] = None,
) -> ConfigModel:
    """Read a YAML file from disk and return its validated Pydantic v2 model."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"YAML configuration not found: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    return validate_config_dict(raw, kind=kind)


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, Mapping):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    return obj


def dump_yaml_canonical(data: Union[Mapping[str, Any], BaseModel]) -> str:
    """Serialize a validated config model or mapping into clean, readable YAML."""
    payload = data.model_dump(exclude_none=True) if isinstance(data, BaseModel) else dict(data)
    clean = _tuples_to_lists(payload)
    return yaml.safe_dump(clean, sort_keys=False, default_flow_style=False)


def generate_unified_diff(
    original_text: str,
    updated_text: str,
    *,
    filename: str = "config.yaml",
    context_lines: int = 3,
) -> str:
    """Generate a unified diff string comparing on-disk YAML against edited text."""
    orig_lines = original_text.splitlines(keepends=True)
    new_lines = updated_text.splitlines(keepends=True)
    diff_iter = difflib.unified_diff(
        orig_lines,
        new_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        n=int(context_lines),
    )
    return "".join(diff_iter)


def save_yaml_safely(
    path: Union[str, Path],
    content: Union[str, Mapping[str, Any], BaseModel],
    *,
    kind: Optional[Literal["phase1_dg", "phase2_prepare"]] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
    physics_pool_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate and atomically write a YAML configuration file.

    Guards enforced BEFORE touching disk:
    1. :func:`assert_path_mutable` raises :class:`ImmutableArtifactError` on
       ``configs/simulation_config.json``, ``data/physics_pool/**``, ``engine/**``,
       or any sealed campaign/view.
    2. Refuses non-``.yaml``/``.yml`` extensions (raises :class:`ImmutableArtifactError`
       for ``.json`` targets and ``ValueError`` for other non-YAML extensions).
    3. Validates the YAML payload with Pydantic v2 (:class:`DGv41Config` / :class:`PrepareV41Config`).
    4. Writes atomically via a temporary file in the destination directory + ``os.replace``.
    """
    target = assert_path_mutable(
        path,
        repo_root=repo_root,
        physics_pool_dir=physics_pool_dir,
    )

    suffix = target.suffix.lower()
    if suffix == ".json":
        raise ImmutableArtifactError(
            f"Refusing to overwrite JSON configuration file '{target}'; "
            "only YAML (.yaml/.yml) configs may be saved."
        )
    if suffix not in {".yaml", ".yml"}:
        raise ValueError(
            f"Target config file '{target}' must have a '.yaml' or '.yml' extension."
        )

    if isinstance(content, str):
        yaml_text = content if content.endswith("\n") else content + "\n"
        raw = yaml.safe_load(yaml_text)
        model = validate_config_dict(raw, kind=kind)
    elif isinstance(content, BaseModel):
        model = validate_config_dict(content.model_dump(exclude_none=True), kind=kind)
        yaml_text = dump_yaml_canonical(model)
    elif isinstance(content, Mapping):
        model = validate_config_dict(content, kind=kind)
        yaml_text = dump_yaml_canonical(content)
    else:
        raise TypeError(f"Unsupported content type for save_yaml_safely: {type(content)!r}")

    original_text = target.read_text(encoding="utf-8") if target.is_file() else ""
    diff_text = generate_unified_diff(original_text, yaml_text, filename=target.name)

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(yaml_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    resolved_kind = "phase1_dg" if isinstance(model, DGv41Config) else "phase2_prepare"
    return {
        "path": str(target),
        "kind": resolved_kind,
        "sha256": compute_file_sha256(target),
        "diff": diff_text,
        "validated_model": model,
    }


__all__ = [
    "ConfigFileEntry",
    "ConfigModel",
    "DEFAULT_TOTAL_DURATION_H",
    "DGv41Config",
    "ESTIMATED_MIB_PER_SCENARIO",
    "ESTIMATED_SEC_PER_SCENARIO_1CORE",
    "EngineV4Section",
    "ImmutableArtifactError",
    "ODD_ALPHA_EPS_REF",
    "ODD_EPS_DRIFT_REF_KG_S",
    "ODD_KC_INLET_REF",
    "OmegaSobolSection",
    "Phase2ProjectionSection",
    "PoolSection",
    "PreparePoolSection",
    "PrepareQAGatesSection",
    "PrepareV41Config",
    "QAGatesSection",
    "ResourceEstimate",
    "SOBOL_EXPONENT_MAX",
    "SOBOL_EXPONENT_MIN",
    "SplitsConfig",
    "VirtualSCADASection",
    "detect_config_kind",
    "discover_config_files",
    "dump_yaml_canonical",
    "estimate_campaign_resources",
    "format_validation_errors",
    "generate_unified_diff",
    "load_and_validate_yaml",
    "save_yaml_safely",
    "validate_config_dict",
    "validate_yaml_text",
]

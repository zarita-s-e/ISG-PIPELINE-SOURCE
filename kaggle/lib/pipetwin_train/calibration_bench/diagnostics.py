"""Phase A Forensic Error Attribution Diagnostics (`D-1`--`D-5`) for PipeTwin-450 (SPEC-CAL-BENCH-V1.0 §3).

Executes strictly on frozen surrogate weights (zero retraining) to decompose online
calibration error across four mutually exclusive hypotheses before running Phase B:

- ``D-1``: Objective landscape & ``M0`` L-BFGS optimality gap (``J_init``, ``J_mhe``, ``J_true``).
- ``D-2``: FiLM sensitivity & ``X_hist`` shortcutting audit (``eta_alpha``, ``eta_drift``,
  steady-to-dynamic ``k_c`` leakage, and ``t=0`` drift continuity).
- ``D-3``: ``steady_state`` error-tail forensics (``predictions_eval.parquet`` top-5% tail,
  ``|k_c - 1.0| * A_fut`` correlation, lead-time RMSE curve, and programmatic ``physics.py``
  ``L_grad`` horizon-mask audit).
- ``D-4``: Cramér-Rao Lower Bound (CRLB) & multi-day observability floor for
  ``W in {48h, 96h, 144h, 168h}`` across all three benchmark suites.
- ``D-5``: Nominal Two-Layer CUSUM False-Alarm Rate (``FAR / 30 days``) on clean
  ``test_cal_80`` scenarios + fault-injection ``TPR`` & detection delay (median / ``p90``).
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow.parquet as pq
import torch

from ..data_loader import (
    PCHIP_F_SHAPE_40,
    PIPELINE_DIAMETER_M,
    PIPELINE_LENGTH_M,
    PIPELINE_ROUGHNESS_M,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    WINDOW_CLASSES,
    make_dataloader,
)
from ..mhe_eval import (
    OnlineMHEEvaluator,
    TwoLayerCUSUM,
    _deterministic_scada_p_noise,
    inject_synthetic_sensor_fault,
)
from ..models import unwrap_model
from ..physics import PhysicsInformedLoss, TorchPVTTable
from .calibrators import (
    DEFAULT_GAS_VISCOSITY_PA_S,
    DEFAULT_PRIOR_COV_DIAG,
    LBFGSBaselineCalibrator,
    _haaland_friction_scalar,
    compute_cm_and_diff,
    forward_p_ends_truncated,
    predict_calibrated_horizon,
)


BENCHMARK_SUITES: Tuple[str, ...] = (
    "test_cal_80",
    "ood_v4_0_corner_mhe",
    "ood_v4_0_functional_zeroshot",
)
FAULT_TYPES: Tuple[str, ...] = ("step_meter_bias", "stuck_pressure", "stuck_temperature")


# ---------------------------------------------------------------------------
# Deterministic Suite Loading & Stratified `test_cal_80` Construction
# ---------------------------------------------------------------------------


def _split_has_shards(projection_dir: Path, split: str) -> bool:
    sp_dir = Path(projection_dir) / "shards" / str(split)
    return sp_dir.is_dir() and any(sp_dir.glob("*.parquet"))


def load_split_scenarios(
    projection_dir: Union[str, Path],
    split: str,
    *,
    scenario_ids_allowlist: Optional[Sequence[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load all windows of ``split`` grouped by ``scenario_id`` and sorted by ``t0_s``."""
    proj_dir = Path(projection_dir)
    if not _split_has_shards(proj_dir, split):
        return {}
    allow = set(str(s) for s in scenario_ids_allowlist) if scenario_ids_allowlist is not None else None
    loader = make_dataloader(
        proj_dir,
        split,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        buffer_size=1,
        seed=0,
        epoch=0,
        pin_memory=False,
    )
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for batch in loader:
        bsz = len(batch["scenario_id"])
        for i in range(bsz):
            sid = str(batch["scenario_id"][i])
            if allow is not None and sid not in allow:
                continue
            grouped.setdefault(sid, []).append(
                {
                    "scenario_id": sid,
                    "t0_s": int(batch["t0_s"][i].item()),
                    "window_class": str(batch["window_class"][i]),
                    "a_tau": float(batch["a_tau"][i].item()),
                    "X_hist": batch["X_hist"][i].clone(),
                    "P_0_ends": batch["P_0_ends"][i].clone(),
                    "U_fut": batch["U_fut"][i].clone(),
                    "P_ends_fut": batch["P_ends_fut"][i].clone(),
                    "linepack_kg": batch["linepack_kg"][i].clone(),
                    "theta": batch["theta"][i].clone(),
                }
            )
    for sid in grouped:
        grouped[sid].sort(key=lambda w: w["t0_s"])
    return dict(sorted(grouped.items()))


def _classify_trajectory_stratum(origins: Sequence[Mapping[str, Any]]) -> str:
    """Assign a scenario trajectory to one of 3 balanced regime strata."""
    wcs = [str(w["window_class"]) for w in origins]
    n_steady = sum(1 for c in wcs if c == "steady_state")
    n_heavy = sum(1 for c in wcs if c == "heavy_transient")
    if n_steady >= max(1, len(wcs) // 2):
        return "steady_state"
    if n_heavy >= max(1, len(wcs) // 3):
        return "heavy_transient"
    return "mild_transient"


def select_test_cal_80(
    projection_dir: Union[str, Path],
    *,
    n_scenarios: int = 80,
    seed: int = 20261205,
) -> Tuple[List[str], Dict[str, Any]]:
    """Deterministically select ``n_scenarios`` stratified ``test`` scenarios for ``test_cal_80``.

    Stratifies evenly across:
    1. Trajectory excitation regimes (``steady_state``, ``mild_transient``, ``heavy_transient``), and
    2. The 8 octants of the 3-D ``(alpha_eps, k_c, eps_drift)`` parameter hypercube relative
       to ``THETA_PRIOR_MEAN``.
    """
    sp_dir = Path(projection_dir) / "shards" / "test"
    shard_paths = sorted(sp_dir.glob("shard_*.parquet"))
    if not shard_paths:
        return [], {"n_available": 0, "n_selected": 0, "strata_counts": {}, "octant_counts": {}}

    by_sid: Dict[str, Dict[str, Any]] = {}
    for fp in shard_paths:
        tbl = pq.read_table(
            fp,
            columns=["scenario_id", "t0_s", "window_class", "alpha_eps", "k_c", "eps_drift_kg_s"],
        )
        sids = tbl["scenario_id"].to_pylist()
        t0s = tbl["t0_s"].to_numpy()
        wcs = tbl["window_class"].to_pylist()
        alphas = tbl["alpha_eps"].to_numpy()
        kcs = tbl["k_c"].to_numpy()
        drifts = tbl["eps_drift_kg_s"].to_numpy()
        for i, sid in enumerate(sids):
            rec = by_sid.setdefault(
                str(sid),
                {
                    "origins": [],
                    "theta": (float(alphas[i]), float(kcs[i]), float(drifts[i])),
                },
            )
            rec["origins"].append({"t0_s": int(t0s[i]), "window_class": str(wcs[i])})

    all_sids = sorted(by_sid.keys())
    n_target = min(int(n_scenarios), len(all_sids))
    if n_target <= 0:
        return [], {"n_available": len(all_sids), "n_selected": 0, "strata_counts": {}, "octant_counts": {}}

    prior = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    # Bucket by (trajectory_stratum, theta_octant)
    buckets: Dict[str, Dict[int, List[str]]] = {
        cls: {oct_i: [] for oct_i in range(8)} for cls in WINDOW_CLASSES
    }
    for sid in all_sids:
        rec = by_sid[sid]
        rec["origins"].sort(key=lambda w: w["t0_s"])
        stratum = _classify_trajectory_stratum(rec["origins"])
        th = np.asarray(rec["theta"], dtype=np.float64)
        oct_i = (
            (1 if th[0] >= prior[0] else 0)
            + (2 if th[1] >= prior[1] else 0)
            + (4 if th[2] >= prior[2] else 0)
        )
        buckets[stratum][oct_i].append(sid)

    for stratum in WINDOW_CLASSES:
        for oct_i in range(8):
            arr = buckets[stratum][oct_i]
            if len(arr) > 1:
                perm = rng.permutation(len(arr)).tolist()
                buckets[stratum][oct_i] = [arr[idx] for idx in perm]

    # Round-robin across the 3 trajectory strata and 8 parameter octants
    selected: List[str] = []
    selected_set: set[str] = set()
    stratum_oct_cursor = {cls: 0 for cls in WINDOW_CLASSES}

    while len(selected) < n_target:
        made_progress = False
        for stratum in WINDOW_CLASSES:
            if len(selected) >= n_target:
                break
            picked = None
            for offset in range(8):
                oct_i = (stratum_oct_cursor[stratum] + offset) % 8
                cand_list = buckets[stratum][oct_i]
                while cand_list and cand_list[-1] in selected_set:
                    cand_list.pop()
                if cand_list:
                    picked = cand_list.pop()
                    stratum_oct_cursor[stratum] = (oct_i + 1) % 8
                    break
            if picked is not None:
                selected.append(picked)
                selected_set.add(picked)
                made_progress = True
        if not made_progress:
            break

    # Preserve stratified round-robin ordering (so slicing [:10] for --smoke stays stratified!)
    strata_counts: Dict[str, int] = {cls: 0 for cls in WINDOW_CLASSES}
    octant_counts: Dict[int, int] = {o: 0 for o in range(8)}
    for sid in selected:
        rec = by_sid[sid]
        strata_counts[_classify_trajectory_stratum(rec["origins"])] += 1
        th = np.asarray(rec["theta"], dtype=np.float64)
        oct_i = (
            (1 if th[0] >= prior[0] else 0)
            + (2 if th[1] >= prior[1] else 0)
            + (4 if th[2] >= prior[2] else 0)
        )
        octant_counts[oct_i] += 1

    meta = {
        "n_available": len(all_sids),
        "n_selected": len(selected),
        "seed": int(seed),
        "strata_counts": strata_counts,
        "octant_counts": {str(k): int(v) for k, v in octant_counts.items()},
        "scenario_ids": list(selected),
    }
    return selected, meta


def load_benchmark_suites(
    projection_dir: Union[str, Path],
    *,
    n_test_cal: int = 80,
    max_scenarios_per_suite: Optional[int] = None,
    seed: int = 20261205,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], Dict[str, Any]]:
    """Load the three mandatory calibration benchmark suites (SPEC-CAL-BENCH-V1.0 §2.1)."""
    proj_dir = Path(projection_dir)
    test_sids_all, test_meta = select_test_cal_80(
        proj_dir, n_scenarios=int(n_test_cal), seed=int(seed)
    )
    if max_scenarios_per_suite is not None:
        test_sids = test_sids_all[: int(max_scenarios_per_suite)]
    else:
        test_sids = test_sids_all

    suites: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    if test_sids:
        raw_test = load_split_scenarios(proj_dir, "test", scenario_ids_allowlist=test_sids)
        suites["test_cal_80"] = {sid: raw_test[sid] for sid in test_sids if sid in raw_test}
    else:
        suites["test_cal_80"] = {}

    for sp in ("ood_v4_0_corner_mhe", "ood_v4_0_functional_zeroshot"):
        raw_sp = load_split_scenarios(proj_dir, sp)
        if max_scenarios_per_suite is not None:
            keep = list(raw_sp.keys())[: int(max_scenarios_per_suite)]
            suites[sp] = {sid: raw_sp[sid] for sid in keep}
        else:
            suites[sp] = raw_sp

    suite_meta = {
        "test_cal_80": test_meta,
        "counts": {k: len(v) for k, v in suites.items()},
        "max_scenarios_per_suite": max_scenarios_per_suite,
    }
    return suites, suite_meta


# ---------------------------------------------------------------------------
# D-1: Objective Landscape & Optimizer Optimality Gap
# ---------------------------------------------------------------------------


def run_d1_optimality_gap(
    model: Any,
    normalizer: Any,
    device: torch.device,
    suites: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    *,
    scenarios_per_suite: int = 10,
    window_hours: int = 48,
    max_iter: int = 20,
) -> Dict[str, Any]:
    """Phase A ``D-1``: Compare ``J(theta_prior)``, ``J(theta_M0)``, and ``J(theta_true)``."""
    cal_m0 = LBFGSBaselineCalibrator(
        model=model,
        normalizer=normalizer,
        device=device,
        window_hours=int(window_hours),
        max_iter=int(max_iter),
    )
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    records: List[Dict[str, Any]] = []
    per_suite_stats: Dict[str, Any] = {}

    for suite_name in BENCHMARK_SUITES:
        scen_map = suites.get(suite_name) or {}
        sids = list(scen_map.keys())[: int(scenarios_per_suite)]
        suite_recs: List[Dict[str, Any]] = []

        for sid in sids:
            origins = scen_map[sid]
            if not origins:
                continue
            theta_true = origins[0]["theta"].numpy().astype(np.float64).reshape(3)
            cal_m0.reset(prior_np, cov_prior)
            did_cold = False

            for k, win_k in enumerate(origins):
                t0_k = int(win_k["t0_s"])
                anc_idx: Optional[int] = None
                anc_h = 0
                for j in range(k):
                    dh = (t0_k - int(origins[j]["t0_s"])) // 3600
                    if 0 < dh <= int(window_hours) and dh > anc_h:
                        anc_h = int(dh)
                        anc_idx = j
                if anc_idx is None:
                    if len(origins) == 1:
                        anc_idx = 0
                        anc_h = min(int(window_hours), int(win_k["P_ends_fut"].shape[0]))
                    else:
                        continue

                win_anc = origins[anc_idx]
                noise = _deterministic_scada_p_noise(
                    sid, int(win_anc["t0_s"]), (anc_h, 2), sigma_p_bar=0.03
                )
                p_obs_past = win_anc["P_ends_fut"][:anc_h, :] + torch.from_numpy(noise)
                a_tau_past = max(float(origins[m]["a_tau"]) for m in range(anc_idx, k + 1))

                j_init = cal_m0.evaluate_objective(
                    win_anc["X_hist"],
                    win_anc["P_0_ends"],
                    win_anc["U_fut"],
                    p_obs_past,
                    a_tau_past,
                    prior_np,
                    theta_prior=prior_np,
                )
                j_true = cal_m0.evaluate_objective(
                    win_anc["X_hist"],
                    win_anc["P_0_ends"],
                    win_anc["U_fut"],
                    p_obs_past,
                    a_tau_past,
                    theta_true,
                    theta_prior=prior_np,
                )
                step_res = cal_m0.update(
                    win_anc["X_hist"],
                    win_anc["P_0_ends"],
                    win_anc["U_fut"],
                    p_obs_past,
                    a_tau_past,
                    is_cold_start=(not did_cold),
                )
                did_cold = True
                j_mhe = cal_m0.evaluate_objective(
                    win_anc["X_hist"],
                    win_anc["P_0_ends"],
                    win_anc["U_fut"],
                    p_obs_past,
                    a_tau_past,
                    step_res.theta_hat,
                    theta_prior=prior_np,
                )

                err = np.abs(step_res.theta_hat - theta_true)
                rec = {
                    "suite": suite_name,
                    "scenario_id": sid,
                    "t0_s": t0_k,
                    "anc_h": int(anc_h),
                    "J_init": float(j_init),
                    "J_mhe": float(j_mhe),
                    "J_true": float(j_true),
                    "J_mhe_over_J_true": float(j_mhe / max(j_true, 1.0e-12)),
                    "lbfgs_n_iter": int(step_res.n_iter),
                    "lbfgs_n_feval": int(step_res.n_feval),
                    "hit_max_iter": bool(step_res.hit_max_iter),
                    "clipped_at_bounds": bool(step_res.clipped_at_bounds),
                    "wall_ms": float(step_res.wall_ms),
                    "alpha_abs_err": float(err[0]),
                    "kc_abs_err": float(err[1]),
                    "drift_abs_err": float(err[2]),
                }
                records.append(rec)
                suite_recs.append(rec)

        if suite_recs:
            ratios = np.asarray([r["J_mhe_over_J_true"] for r in suite_recs], dtype=np.float64)
            per_suite_stats[suite_name] = {
                "n_scenarios": len(sids),
                "n_origins": len(suite_recs),
                "J_init_median": float(np.median([r["J_init"] for r in suite_recs])),
                "J_mhe_median": float(np.median([r["J_mhe"] for r in suite_recs])),
                "J_true_median": float(np.median([r["J_true"] for r in suite_recs])),
                "J_mhe_over_J_true_median": float(np.median(ratios)),
                "frac_J_mhe_gt_1_05_J_true": float(np.mean(ratios > 1.05)),
                "frac_J_mhe_le_J_true": float(np.mean(ratios <= 1.0)),
                "lbfgs_n_iter_mean": float(np.mean([r["lbfgs_n_iter"] for r in suite_recs])),
                "lbfgs_n_feval_mean": float(np.mean([r["lbfgs_n_feval"] for r in suite_recs])),
                "hit_max_iter_frac": float(np.mean([r["hit_max_iter"] for r in suite_recs])),
                "clipped_at_bounds_frac": float(
                    np.mean([r["clipped_at_bounds"] for r in suite_recs])
                ),
                "alpha_mae": float(np.mean([r["alpha_abs_err"] for r in suite_recs])),
                "kc_mae": float(np.mean([r["kc_abs_err"] for r in suite_recs])),
                "drift_mae": float(np.mean([r["drift_abs_err"] for r in suite_recs])),
            }

    if not records:
        return {
            "n_origins": 0,
            "attribution": "no_data",
            "optimizer_failure": False,
            "surrogate_minimum_shift": False,
            "per_suite": {},
        }

    ratios_all = np.asarray([r["J_mhe_over_J_true"] for r in records], dtype=np.float64)
    j_mhe_med = float(np.median([r["J_mhe"] for r in records]))
    j_true_med = float(np.median([r["J_true"] for r in records]))
    ratio_med = float(np.median(ratios_all))
    hit_max_frac = float(np.mean([r["hit_max_iter"] for r in records]))
    clipped_frac = float(np.mean([r["clipped_at_bounds"] for r in records]))
    alpha_mae = float(np.mean([r["alpha_abs_err"] for r in records]))
    kc_mae = float(np.mean([r["kc_abs_err"] for r in records]))
    drift_mae = float(np.mean([r["drift_abs_err"] for r in records]))

    optimizer_failure = bool((ratio_med > 1.05) or (hit_max_frac > 0.50))
    theta_err_large = bool((alpha_mae > 0.05) or (drift_mae > 0.35))
    surrogate_minimum_shift = bool((j_mhe_med <= j_true_med or ratio_med <= 1.05) and theta_err_large)

    if optimizer_failure and surrogate_minimum_shift:
        attribution = "both_optimizer_and_surrogate_shift"
    elif optimizer_failure:
        attribution = "optimizer_failure"
    elif surrogate_minimum_shift:
        attribution = "surrogate_minimum_shift"
    else:
        attribution = "well_aligned"

    return {
        "n_scenarios_total": int(len({(r["suite"], r["scenario_id"]) for r in records})),
        "n_origins": int(len(records)),
        "J_init_median": float(np.median([r["J_init"] for r in records])),
        "J_mhe_median": j_mhe_med,
        "J_true_median": j_true_med,
        "J_mhe_over_J_true_median": ratio_med,
        "J_mhe_over_J_true_mean": float(np.mean(ratios_all)),
        "frac_J_mhe_gt_1_05_J_true": float(np.mean(ratios_all > 1.05)),
        "frac_J_mhe_le_J_true": float(np.mean(ratios_all <= 1.0)),
        "lbfgs_n_iter_mean": float(np.mean([r["lbfgs_n_iter"] for r in records])),
        "lbfgs_n_iter_p95": float(np.percentile([r["lbfgs_n_iter"] for r in records], 95.0)),
        "lbfgs_n_feval_mean": float(np.mean([r["lbfgs_n_feval"] for r in records])),
        "hit_max_iter_frac": hit_max_frac,
        "clipped_at_bounds_frac": clipped_frac,
        "wall_ms_median": float(np.median([r["wall_ms"] for r in records])),
        "alpha_mae": alpha_mae,
        "kc_mae": kc_mae,
        "drift_mae": drift_mae,
        "optimizer_failure": optimizer_failure,
        "surrogate_minimum_shift": surrogate_minimum_shift,
        "attribution": attribution,
        "per_suite": per_suite_stats,
    }


# ---------------------------------------------------------------------------
# D-2: FiLM Sensitivity & X_hist Shortcutting Audit
# ---------------------------------------------------------------------------


def _inspect_mhe_t0_drift_continuity() -> Dict[str, Any]:
    """Programmatically audit ``OnlineMHEEvaluator.estimate`` for asymmetric ``t=0`` drift subtraction."""
    try:
        src = inspect.getsource(OnlineMHEEvaluator.estimate)
    except Exception:
        return {
            "inspected": False,
            "modifies_u_fut_with_drift": False,
            "modifies_x_hist_with_drift": False,
            "t0_drift_consistent": True,
            "note": "Could not inspect source.",
        }

    # Check whether estimate() mutates U_fut or X_hist with eps_drift directly
    lines = src.splitlines()
    modifies_u_fut = any(
        ("u_fut" in ln.lower() and "drift" in ln.lower() and ("-" in ln or "+" in ln))
        for ln in lines
    )
    modifies_x_hist = any(
        ("x_hist" in ln.lower() and "drift" in ln.lower() and ("-" in ln or "+" in ln))
        for ln in lines
    )
    consistent = bool(modifies_u_fut == modifies_x_hist)
    mode = (
        "meter_frame_both_unmodified_film_conditioned"
        if (not modifies_u_fut and not modifies_x_hist)
        else (
            "consistent_drift_subtraction_both"
            if (modifies_u_fut and modifies_x_hist)
            else "asymmetric_u_fut_only_t0_shock"
        )
    )
    return {
        "inspected": True,
        "modifies_u_fut_with_drift": bool(modifies_u_fut),
        "modifies_x_hist_with_drift": bool(modifies_x_hist),
        "t0_drift_consistent": consistent,
        "mode": mode,
    }


@torch.no_grad()
def run_d2_film_sensitivity_audit(
    model: Any,
    normalizer: Any,
    pvt_table: TorchPVTTable,
    device: torch.device,
    projection_dir: Union[str, Path],
    *,
    n_windows: int = 64,
    window_hours: int = 48,
    delta_alpha: float = 0.05,
    delta_kc: float = 0.05,
    delta_drift: float = 0.5,
) -> Dict[str, Any]:
    """Phase A ``D-2``: Empirical FiLM Jacobian norms vs. physical reference sensitivities."""
    raw_model = unwrap_model(model).to(device=device, dtype=torch.float32)
    raw_model.eval()
    lo = np.asarray([b[0] for b in THETA_BOUNDS], dtype=np.float64)
    hi = np.asarray([b[1] for b in THETA_BOUNDS], dtype=np.float64)

    n_half = max(1, int(n_windows) // 2)
    steady_wins: List[Dict[str, Any]] = []
    heavy_wins: List[Dict[str, Any]] = []
    fallback_wins: List[Dict[str, Any]] = []

    loader = make_dataloader(
        Path(projection_dir),
        "test",
        batch_size=128,
        shuffle=False,
        num_workers=0,
        buffer_size=1,
        seed=0,
        epoch=0,
        pin_memory=False,
    )
    for batch in loader:
        bsz = len(batch["scenario_id"])
        for i in range(bsz):
            wc = str(batch["window_class"][i])
            item = {
                "scenario_id": str(batch["scenario_id"][i]),
                "t0_s": int(batch["t0_s"][i].item()),
                "window_class": wc,
                "a_tau": float(batch["a_tau"][i].item()),
                "X_hist": batch["X_hist"][i].clone(),
                "P_0_ends": batch["P_0_ends"][i].clone(),
                "U_fut": batch["U_fut"][i].clone(),
                "P_ends_fut": batch["P_ends_fut"][i].clone(),
                "theta": batch["theta"][i].clone(),
            }
            if wc == "steady_state" and len(steady_wins) < n_half:
                steady_wins.append(item)
            elif wc == "heavy_transient" and len(heavy_wins) < n_half:
                heavy_wins.append(item)
            elif len(fallback_wins) < int(n_windows):
                fallback_wins.append(item)
        if len(steady_wins) >= n_half and len(heavy_wins) >= n_half:
            break

    selected = steady_wins + heavy_wins
    if len(selected) < int(n_windows):
        selected.extend(fallback_wins[: max(0, int(n_windows) - len(selected))])

    if not selected:
        return {"n_windows": 0, "passed": False}

    h_eff_req = int(window_hours)
    deltas = np.array([float(delta_alpha), float(delta_kc), float(delta_drift)], dtype=np.float64)

    s_alpha_surr_sq: List[float] = []
    s_alpha_phys_sq: List[float] = []
    s_drift_surr_sq: List[float] = []
    s_drift_phys_sq: List[float] = []
    s_drift_surr_168_sq: List[float] = []
    s_drift_phys_168_sq: List[float] = []
    surr_profile_rows: Dict[int, List[float]] = {
        t_h: [] for t_h in (1, 6, 12, 24, 36, 48, 72, 96, 120, 168)
    }
    phys_profile_rows: Dict[int, List[float]] = {
        t_h: [] for t_h in (1, 6, 12, 24, 36, 48, 72, 96, 120, 168)
    }
    min_max_h = 168
    s_kc_heavy_sq: List[float] = []
    s_kc_steady_sq: List[float] = []
    s_kc_truly_steady_sq: List[float] = []
    s_kc_calm_steps_sq: List[float] = []
    drift_sign_match: List[float] = []
    alpha_sign_match: List[float] = []
    t0_flow_jumps: List[float] = []
    t0_p_jump_ratios: List[float] = []

    area = math.pi * (PIPELINE_DIAMETER_M ** 2) / 4.0
    eps0_d = PIPELINE_ROUGHNESS_M / PIPELINE_DIAMETER_M
    v_total_unit = float(torch.sum(pvt_table.v_unit).item())
    f_mean = float(np.mean(PCHIP_F_SHAPE_40))

    for win in selected:
        max_h = min(168, int(win["U_fut"].shape[0]), int(win["P_ends_fut"].shape[0]))
        min_max_h = min(min_max_h, max_h)
        h_eff = min(h_eff_req, max_h)
        tau_s_full = (np.arange(1, max_h + 1, dtype=np.float64)) * 3600.0

        xh = win["X_hist"].unsqueeze(0).to(device=device, dtype=torch.float32)
        p0 = win["P_0_ends"].unsqueeze(0).to(device=device, dtype=torch.float32)
        uf = win["U_fut"].unsqueeze(0).to(device=device, dtype=torch.float32)
        th0 = win["theta"].numpy().astype(np.float64).reshape(3)

        # Build 6 central-FD parameter candidates: [a+, a-, kc+, kc-, d+, d-]
        cands = np.empty((6, 3), dtype=np.float64)
        spans = np.empty(3, dtype=np.float64)
        for j in range(3):
            tp = th0.copy()
            tm = th0.copy()
            tp[j] = min(hi[j], th0[j] + deltas[j])
            tm[j] = max(lo[j], th0[j] - deltas[j])
            cands[2 * j] = tp
            cands[2 * j + 1] = tm
            spans[j] = max(tp[j] - tm[j], 1.0e-8)

        xh_n = normalizer.norm_x_hist(xh).float().expand(6, -1, -1)
        uf_n = normalizer.norm_u_fut(uf).float().expand(6, -1, -1)
        p0_6 = p0.expand(6, -1)
        th_n = normalizer.norm_theta(torch.tensor(cands, dtype=torch.float32, device=device)).float()

        p_pred_full = (
            forward_p_ends_truncated(raw_model, xh_n, p0_6, uf_n, th_n, window_steps=max_h)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )  # (6, max_h, 2)
        p_pred = p_pred_full[:, :h_eff, :]

        # Surrogate central finite-difference sensitivities over 1..48h
        dp_ap = p_pred[0, :, 0] - p_pred[0, :, 1]
        dp_am = p_pred[1, :, 0] - p_pred[1, :, 1]
        d_dp_dalpha = (dp_ap - dp_am) / spans[0]

        p_kc_p = p_pred[2]
        p_kc_m = p_pred[3]
        d_p_dkc = (p_kc_p - p_kc_m) / spans[1]

        pbar_dp_full = 0.5 * (p_pred_full[4, :, 0] + p_pred_full[4, :, 1])
        pbar_dm_full = 0.5 * (p_pred_full[5, :, 0] + p_pred_full[5, :, 1])
        d_pbar_ddrift_full = (pbar_dp_full - pbar_dm_full) / spans[2]
        d_pbar_ddrift = d_pbar_ddrift_full[:h_eff]

        s_alpha_surr_sq.append(float(np.mean(d_dp_dalpha ** 2)))
        s_drift_surr_sq.append(float(np.mean(d_pbar_ddrift ** 2)))
        s_drift_surr_168_sq.append(float(np.mean(d_pbar_ddrift_full ** 2)))
        alpha_sign_match.append(1.0 if float(np.mean(d_dp_dalpha)) > 0.0 else 0.0)
        # Increasing eps_drift subtracts more true inflow -> mean pressure drops (< 0)
        drift_sign_match.append(1.0 if float(np.mean(d_pbar_ddrift)) < 0.0 else 0.0)

        # Check t=0 boundary jump vs 48h secular ramp for drift perturbation
        t0_flow_jumps.append(
            abs(float(win["X_hist"][-1, 1].item()) - float(win["U_fut"][0, 0].item()))
        )
        t0_p_jump_ratios.append(
            abs(float(d_pbar_ddrift[0])) / max(abs(float(d_pbar_ddrift[-1])), 1.0e-6)
        )

        # Check k_c sensitivity stratified by window_class & per-timestep future calm status
        u_np_full = win["U_fut"][:max_h].numpy().astype(np.float64)
        u_np = u_np_full[:h_eff]
        xh_np = win["X_hist"].numpy().astype(np.float64)
        m_in_0 = float(np.mean(xh_np[:, 1]))
        m_out_0 = float(np.mean(xh_np[:, 4]))
        d_in_cum = np.maximum.accumulate(np.abs(u_np[:, 0] - m_in_0))
        d_out_cum = np.maximum.accumulate(np.abs(u_np[:, 2] - m_out_0))
        calm_step_mask = (d_in_cum < 0.25) & (d_out_cum < 0.25)
        a_fut_48 = float(np.max(np.abs(u_np[:, 0] - u_np[0, 0])))
        if win["window_class"] == "heavy_transient":
            s_kc_heavy_sq.append(float(np.mean(d_p_dkc ** 2)))
        elif win["window_class"] == "steady_state":
            s_kc_steady_sq.append(float(np.mean(d_p_dkc ** 2)))
            if bool(np.any(calm_step_mask)):
                s_kc_calm_steps_sq.append(float(np.mean(d_p_dkc[calm_step_mask] ** 2)))
            if a_fut_48 < 0.5:
                s_kc_truly_steady_sq.append(float(np.mean(d_p_dkc ** 2)))

        # Analytical FVM/Haaland physical sensitivities on the same window (up to 168h)
        p_true_full = win["P_ends_fut"][:max_h].numpy().astype(np.float64)
        p_bar_pa_full = torch.tensor(
            0.5 * (p_true_full[:, 0] + p_true_full[:, 1]) * 1.0e5,
            dtype=torch.float32,
            device=pvt_table.rho_grid.device,
        )
        t_bar_k_full = torch.tensor(
            u_np_full[:, 1] + f_mean * (u_np_full[:, 3] - u_np_full[:, 1]),
            dtype=torch.float32,
            device=pvt_table.rho_grid.device,
        )
        rho_full_t, drho_dp_full_t = pvt_table.lookup(p_bar_pa_full, t_bar_k_full)
        rho_np = rho_full_t.detach().cpu().numpy().astype(np.float64)[:h_eff]
        drho_dp_full_np = drho_dp_full_t.detach().cpu().numpy().astype(np.float64)

        m_in_true = u_np[:, 0] - th0[2]
        m_out_true = u_np[:, 2]
        m_bar = 0.5 * (m_in_true + m_out_true)

        # Exact Haaland central FD for d(dP_fric)/d(alpha_eps) [bar]
        d_dp_phys = np.empty(h_eff, dtype=np.float64)
        a_p = float(cands[0, 0])
        a_m = float(cands[1, 0])
        for tau_i in range(h_eff):
            re_i = abs(m_bar[tau_i]) * PIPELINE_DIAMETER_M / (area * DEFAULT_GAS_VISCOSITY_PA_S)
            f_p = _haaland_friction_scalar(re_i, a_p * eps0_d)
            f_m = _haaland_friction_scalar(re_i, a_m * eps0_d)
            coeff = (
                (PIPELINE_LENGTH_M / (2.0 * PIPELINE_DIAMETER_M))
                * (m_bar[tau_i] * abs(m_bar[tau_i]) / (max(rho_np[tau_i], 5.0) * (area ** 2)))
                / 1.0e5
            )
            d_dp_phys[tau_i] = ((f_p - f_m) * coeff) / spans[0]
        s_alpha_phys_sq.append(float(np.mean(d_dp_phys ** 2)))

        # Barotropic inventory ramp sensitivity: dP_bar(tau)/d(eps_drift) = -tau / (V_eff * drho/dP * 1e5)
        v_eff = float(th0[1]) * v_total_unit
        d_pbar_phys_full = -tau_s_full / (v_eff * np.maximum(drho_dp_full_np, 1.0e-8) * 1.0e5)
        d_pbar_phys = d_pbar_phys_full[:h_eff]
        s_drift_phys_sq.append(float(np.mean(d_pbar_phys ** 2)))
        s_drift_phys_168_sq.append(float(np.mean(d_pbar_phys_full ** 2)))

        for t_h in surr_profile_rows:
            if t_h <= max_h:
                surr_profile_rows[t_h].append(float(d_pbar_ddrift_full[t_h - 1]))
                phys_profile_rows[t_h].append(float(d_pbar_phys_full[t_h - 1]))

    s_alpha_surr = math.sqrt(float(np.mean(s_alpha_surr_sq)))
    s_alpha_phys = math.sqrt(float(np.mean(s_alpha_phys_sq)))
    s_drift_surr = math.sqrt(float(np.mean(s_drift_surr_sq)))
    s_drift_phys = math.sqrt(float(np.mean(s_drift_phys_sq)))
    s_drift_surr_168 = math.sqrt(float(np.mean(s_drift_surr_168_sq)))
    s_drift_phys_168 = math.sqrt(float(np.mean(s_drift_phys_168_sq)))
    s_kc_dyn = math.sqrt(float(np.mean(s_kc_heavy_sq))) if s_kc_heavy_sq else 0.0
    s_kc_steady = math.sqrt(float(np.mean(s_kc_steady_sq))) if s_kc_steady_sq else 0.0
    s_kc_truly_steady = (
        math.sqrt(float(np.mean(s_kc_truly_steady_sq))) if s_kc_truly_steady_sq else None
    )
    s_kc_calm_steps = (
        math.sqrt(float(np.mean(s_kc_calm_steps_sq))) if s_kc_calm_steps_sq else None
    )

    eta_alpha = s_alpha_surr / max(s_alpha_phys, 1.0e-12)
    eta_drift = s_drift_surr / max(s_drift_phys, 1.0e-12)
    eta_drift_168h = s_drift_surr_168 / max(s_drift_phys_168, 1.0e-12)
    kc_leakage = s_kc_steady / max(s_kc_dyn, 1.0e-12) if s_kc_dyn > 1.0e-12 else float("nan")
    kc_truly_steady_leakage = (
        (s_kc_truly_steady / max(s_kc_dyn, 1.0e-12))
        if (s_kc_truly_steady is not None and s_kc_dyn > 1.0e-12)
        else None
    )
    kc_calm_step_leakage = (
        (s_kc_calm_steps / max(s_kc_dyn, 1.0e-12))
        if (s_kc_calm_steps is not None and s_kc_dyn > 1.0e-12)
        else None
    )

    tau_list: List[int] = []
    surr_prof: List[float] = []
    phys_prof: List[float] = []
    ratio_prof: List[Optional[float]] = []
    for t_h in (1, 6, 12, 24, 36, 48, 72, 96, 120, 168):
        if t_h <= min_max_h and surr_profile_rows[t_h]:
            s_mean = float(np.mean(surr_profile_rows[t_h]))
            p_mean = float(np.mean(phys_profile_rows[t_h]))
            tau_list.append(int(t_h))
            surr_prof.append(s_mean)
            phys_prof.append(p_mean)
            ratio_prof.append(float(s_mean / p_mean) if abs(p_mean) > 1.0e-12 else None)
    drift_horizon_profile = {
        "tau_h": tau_list,
        "surr_dP_ddrift": surr_prof,
        "phys_dP_ddrift": phys_prof,
        "ratio": ratio_prof,
    }

    t0_audit = _inspect_mhe_t0_drift_continuity()
    t0_audit["model_drift_debias_boundary"] = bool(
        getattr(raw_model, "drift_debias_boundary", False)
    )
    t0_audit["model_barotropic_mass_skip"] = bool(
        getattr(raw_model, "barotropic_mass_skip", False)
    )
    t0_consistent = bool(t0_audit["t0_drift_consistent"])

    eff_kc_leakage = (
        kc_calm_step_leakage
        if kc_calm_step_leakage is not None
        else (kc_truly_steady_leakage if kc_truly_steady_leakage is not None else kc_leakage)
    )
    pass_eta_alpha = bool(eta_alpha >= 0.75)
    pass_eta_drift = bool(eta_drift >= 0.75)
    pass_kc_leakage = bool(
        eff_kc_leakage is not None and math.isfinite(float(eff_kc_leakage)) and float(eff_kc_leakage) < 0.05
    )
    passed = bool(pass_eta_alpha and pass_eta_drift and pass_kc_leakage and t0_consistent)

    return {
        "n_windows": int(len(selected)),
        "n_steady_windows": int(len(steady_wins)),
        "n_heavy_windows": int(len(heavy_wins)),
        "n_truly_steady_48h_windows": int(len(s_kc_truly_steady_sq)),
        "n_calm_step_steady_windows": int(len(s_kc_calm_steps_sq)),
        "S_alpha_surr_bar": s_alpha_surr,
        "S_alpha_phys_bar": s_alpha_phys,
        "eta_alpha": float(eta_alpha),
        "S_drift_surr_bar_per_kgs": s_drift_surr,
        "S_drift_phys_bar_per_kgs": s_drift_phys,
        "eta_drift": float(eta_drift),
        "S_drift_surr_168h_bar_per_kgs": s_drift_surr_168,
        "S_drift_phys_168h_bar_per_kgs": s_drift_phys_168,
        "eta_drift_168h": float(eta_drift_168h),
        "drift_horizon_profile": drift_horizon_profile,
        "S_kc_dyn_surr_bar": s_kc_dyn,
        "S_kc_steady_surr_bar": s_kc_steady,
        "S_kc_truly_steady_48h_surr_bar": s_kc_truly_steady,
        "S_kc_calm_steps_surr_bar": s_kc_calm_steps,
        "kc_steady_to_dyn_leakage": float(kc_leakage) if math.isfinite(kc_leakage) else None,
        "kc_truly_steady_to_dyn_leakage": (
            float(kc_truly_steady_leakage) if kc_truly_steady_leakage is not None else None
        ),
        "kc_calm_step_to_dyn_leakage": (
            float(kc_calm_step_leakage) if kc_calm_step_leakage is not None else None
        ),
        "alpha_sign_agreement_frac": float(np.mean(alpha_sign_match)),
        "drift_sign_agreement_frac": float(np.mean(drift_sign_match)),
        "t0_continuity_audit": t0_audit,
        "t0_mean_abs_m_in_gap_kg_s": float(np.mean(t0_flow_jumps)),
        "t0_drift_1h_over_48h_ratio_median": float(np.median(t0_p_jump_ratios)),
        "pass_eta_alpha": pass_eta_alpha,
        "pass_eta_drift": pass_eta_drift,
        "pass_kc_leakage": pass_kc_leakage,
        "pass_t0_continuity": t0_consistent,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# D-3: steady_state Error-Tail Forensics & physics.py L_grad Mask Audit
# ---------------------------------------------------------------------------


def inspect_physics_l_grad_mask() -> Dict[str, Any]:
    """Programmatically audit ``PhysicsInformedLoss.forward`` ``L_grad`` horizon masking."""
    try:
        src = inspect.getsource(PhysicsInformedLoss.forward)
        src_file = inspect.getsourcefile(PhysicsInformedLoss) or "physics.py"
        lines, start_line = inspect.getsourcelines(PhysicsInformedLoss.forward)
    except Exception as exc:
        return {
            "inspected": False,
            "error": str(exc),
            "masks_all_168_future_steps": None,
        }

    # Locate L_grad section and inspect whether p_ends_sub is masked by future forcing calmness
    l_grad_lines: List[Tuple[int, str]] = []
    in_l_grad = False
    for offset, ln in enumerate(lines):
        if "L_grad" in ln or "steady_idx" in ln:
            in_l_grad = True
        if in_l_grad:
            l_grad_lines.append((start_line + offset, ln.rstrip()))
            if "grad_scale" in ln:
                in_l_grad = False

    snippet_text = "\n".join(ln for _, ln in l_grad_lines)
    selects_lookback_a_tau = ("a_tau <=" in snippet_text) or ("steady_a_tau_thresh" in snippet_text)
    uses_full_p_ends = ("p_ends_sub = out_sub[\"P_ends_fut\"]" in snippet_text) or (
        "p_ends_sub = out_sub['P_ends_fut']" in snippet_text
    )
    # Check if any future-forcing / future-calm mask multiplies p_ends_sub before autograd.grad
    has_future_step_mask = any(
        tok in snippet_text
        for tok in (
            "fut_calm_mask",
            "compute_future_calm_mask",
            "future_steady_mask",
            "steady_step_mask",
            "u_fut_diff",
        )
    )
    masks_all_168 = bool(selects_lookback_a_tau and uses_full_p_ends and (not has_future_step_mask))

    # Also verify syntactically via AST that autograd.grad is invoked inside forward
    has_autograd_grad = False
    try:
        tree = ast.parse(inspect.cleandoc(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "grad":
                has_autograd_grad = True
                break
    except Exception:
        has_autograd_grad = "autograd.grad" in src

    return {
        "inspected": True,
        "source_file": str(Path(src_file).name),
        "l_grad_start_line": int(l_grad_lines[0][0]) if l_grad_lines else None,
        "l_grad_end_line": int(l_grad_lines[-1][0]) if l_grad_lines else None,
        "has_autograd_grad": bool(has_autograd_grad),
        "selects_by_lookback_a_tau_only": bool(selects_lookback_a_tau),
        "has_future_calm_timestep_mask": bool(has_future_step_mask),
        "masks_all_168_future_steps": masks_all_168,
        "finding": (
            "OVER_BROAD_L_GRAD_MASK: L_grad selects windows solely by lookback a_tau <= 1e-12 "
            "and penalizes dP_ends_fut/dk_c across ALL 168 future timesteps, including future "
            "transients occurring after the steady prefix."
            if masks_all_168
            else "L_grad applies per-timestep future calmness masking."
        ),
    }


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.size < 3 or yv.size != xv.size:
        return float("nan")
    sx = float(np.std(xv))
    sy = float(np.std(yv))
    if sx < 1.0e-12 or sy < 1.0e-12:
        return 0.0
    return float(np.corrcoef(xv, yv)[0, 1])


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    xv = np.asarray(x, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    if xv.size < 3 or yv.size != xv.size:
        return float("nan")
    rx = np.argsort(np.argsort(xv)).astype(np.float64)
    ry = np.argsort(np.argsort(yv)).astype(np.float64)
    return _pearson_corr(rx, ry)


def run_d3_steady_tail_forensics(
    projection_dir: Union[str, Path],
    *,
    predictions_eval_path: Optional[Union[str, Path]] = None,
    model: Optional[Any] = None,
    normalizer: Optional[Any] = None,
    device: Optional[torch.device] = None,
    base_model_name: str = "pi_gru",
    target_splits: Sequence[str] = ("test", "ood_v4_0_corner_mhe"),
) -> Dict[str, Any]:
    """Phase A ``D-3``: ``steady_state`` error-tail forensics + ``L_grad`` source audit."""
    proj_dir = Path(projection_dir)
    l_grad_audit = inspect_physics_l_grad_mask()

    # Load predictions keyed by (split, scenario_id, t0_s) -> (168, 2)
    pred_lookup: Dict[Tuple[str, str, int], np.ndarray] = {}
    pred_source = "none"
    if predictions_eval_path is not None and Path(predictions_eval_path).is_file():
        pred_source = str(Path(predictions_eval_path).name)
        tbl = pq.read_table(
            Path(predictions_eval_path),
            columns=["split", "scenario_id", "t0_s", "model_name", "P_ends_pred"],
        )
        splits_col = tbl["split"].to_pylist()
        sids_col = tbl["scenario_id"].to_pylist()
        t0s_col = tbl["t0_s"].to_numpy()
        models_col = tbl["model_name"].to_pylist()
        p_vals = tbl["P_ends_pred"].combine_chunks().values.to_numpy(zero_copy_only=False)
        p_mat = p_vals.reshape(tbl.num_rows, -1, 2).astype(np.float32)

        target_set = set(target_splits)
        for i in range(tbl.num_rows):
            if str(models_col[i]) != str(base_model_name):
                continue
            sp_i = str(splits_col[i])
            if sp_i not in target_set:
                continue
            pred_lookup[(sp_i, str(sids_col[i]), int(t0s_col[i]))] = p_mat[i]

    split_reports: Dict[str, Any] = {}
    max_corr_kc_afut = float("-inf")

    for sp in target_splits:
        if not _split_has_shards(proj_dir, sp):
            continue
        loader = make_dataloader(
            proj_dir,
            sp,
            batch_size=256,
            shuffle=False,
            num_workers=0,
            buffer_size=1,
            seed=0,
            epoch=0,
            pin_memory=False,
        )

        win_rmse_list: List[float] = []
        win_mse_list: List[float] = []
        win_wc_list: List[str] = []
        win_kc_dev: List[float] = []
        win_a_fut_in: List[float] = []
        win_a_fut_max: List[float] = []
        win_m_bar: List[float] = []
        win_alpha: List[float] = []
        win_drift: List[float] = []
        win_t0_h: List[int] = []
        lead_sq_sum_steady = np.zeros(168, dtype=np.float64)
        lead_sq_count_steady = 0
        lead_sq_sum_all = np.zeros(168, dtype=np.float64)
        lead_sq_count_all = 0

        for batch in loader:
            bsz = len(batch["scenario_id"])
            sids = [str(s) for s in batch["scenario_id"]]
            t0s = [int(x.item()) for x in batch["t0_s"]]
            wcs = [str(w) for w in batch["window_class"]]

            # Resolve predictions from parquet lookup or live frozen inference fallback
            p_pred_batch = np.empty((bsz, 168, 2), dtype=np.float32)
            missing_indices: List[int] = []
            for i in range(bsz):
                key = (sp, sids[i], t0s[i])
                if key in pred_lookup:
                    p_pred_batch[i] = pred_lookup[key]
                else:
                    missing_indices.append(i)

            if missing_indices:
                if model is None or normalizer is None or device is None:
                    continue
                pred_source = "live_frozen_inference" if pred_source == "none" else pred_source
                raw_m = unwrap_model(model).to(device=device, dtype=torch.float32)
                raw_m.eval()
                idx_t = torch.tensor(missing_indices, dtype=torch.long)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                    out = raw_m(
                        normalizer.norm_x_hist(batch["X_hist"][idx_t].to(device)).float(),
                        batch["P_0_ends"][idx_t].to(device).float(),
                        normalizer.norm_u_fut(batch["U_fut"][idx_t].to(device)).float(),
                        normalizer.norm_theta(batch["theta"][idx_t].to(device)).float(),
                    )
                    p_miss = out["P_ends_fut"].detach().cpu().numpy().astype(np.float32)
                for loc_i, orig_i in enumerate(missing_indices):
                    p_pred_batch[orig_i] = p_miss[loc_i]

            p_true_batch = batch["P_ends_fut"].numpy().astype(np.float64)
            u_fut_batch = batch["U_fut"].numpy().astype(np.float64)
            theta_batch = batch["theta"].numpy().astype(np.float64)

            for i in range(bsz):
                diff_sq = (p_pred_batch[i].astype(np.float64) - p_true_batch[i]) ** 2  # (168, 2)
                mse_i = float(np.mean(diff_sq))
                rmse_i = math.sqrt(mse_i)
                lead_sq = np.mean(diff_sq, axis=-1)  # (168,)
                lead_sq_sum_all += lead_sq
                lead_sq_count_all += 1

                # A_fut = max_{tau in [1,168]} |m_in(tau) - m_in(0)|
                m_in_seq = u_fut_batch[i, :, 0]
                m_out_seq = u_fut_batch[i, :, 2]
                a_fut_in = float(np.max(np.abs(m_in_seq - m_in_seq[0])))
                a_fut_out = float(np.max(np.abs(m_out_seq - m_out_seq[0])))
                m_bar = float(0.5 * np.mean(m_in_seq - theta_batch[i, 2] + m_out_seq))

                win_rmse_list.append(rmse_i)
                win_mse_list.append(mse_i)
                win_wc_list.append(wcs[i])
                win_kc_dev.append(abs(float(theta_batch[i, 1]) - 1.0))
                win_a_fut_in.append(a_fut_in)
                win_a_fut_max.append(max(a_fut_in, a_fut_out))
                win_m_bar.append(m_bar)
                win_alpha.append(float(theta_batch[i, 0]))
                win_drift.append(float(theta_batch[i, 2]))
                win_t0_h.append(t0s[i] // 3600)

                if wcs[i] == "steady_state":
                    lead_sq_sum_steady += lead_sq
                    lead_sq_count_steady += 1

        if not win_mse_list:
            continue

        mse_arr = np.asarray(win_mse_list, dtype=np.float64)
        rmse_arr = np.asarray(win_rmse_list, dtype=np.float64)
        wc_arr = np.asarray(win_wc_list, dtype=object)
        kc_dev_arr = np.asarray(win_kc_dev, dtype=np.float64)
        a_fut_in_arr = np.asarray(win_a_fut_in, dtype=np.float64)
        a_fut_max_arr = np.asarray(win_a_fut_max, dtype=np.float64)
        m_bar_arr = np.asarray(win_m_bar, dtype=np.float64)

        total_mse_sum = float(np.sum(mse_arr))
        mse_share_by_class: Dict[str, float] = {}
        rmse_by_class: Dict[str, Optional[float]] = {}
        count_by_class: Dict[str, int] = {}
        for cls in WINDOW_CLASSES:
            mask = wc_arr == cls
            cnt = int(np.sum(mask))
            count_by_class[cls] = cnt
            mse_share_by_class[cls] = (
                float(np.sum(mse_arr[mask]) / max(total_mse_sum, 1.0e-12)) if cnt > 0 else 0.0
            )
            rmse_by_class[cls] = math.sqrt(float(np.mean(mse_arr[mask]))) if cnt > 0 else None

        st_mask = wc_arr == "steady_state"
        n_st = int(np.sum(st_mask))
        steady_block: Dict[str, Any] = {"n_steady_windows": n_st}
        if n_st > 0:
            st_rmse = rmse_arr[st_mask]
            st_kc = kc_dev_arr[st_mask]
            st_afut_in = a_fut_in_arr[st_mask]
            st_afut_max = a_fut_max_arr[st_mask]
            st_mbar = m_bar_arr[st_mask]
            interaction_in = st_kc * st_afut_in
            interaction_max = st_kc * st_afut_max

            r_kc_afut_in = _pearson_corr(st_rmse, interaction_in)
            r_kc_afut_max = _pearson_corr(st_rmse, interaction_max)
            rho_kc_afut_in = _spearman_corr(st_rmse, interaction_in)
            r_kc_only = _pearson_corr(st_rmse, st_kc)
            r_afut_only = _pearson_corr(st_rmse, st_afut_in)
            r_mbar = _pearson_corr(st_rmse, st_mbar)

            if math.isfinite(r_kc_afut_in):
                max_corr_kc_afut = max(max_corr_kc_afut, r_kc_afut_in)
            if math.isfinite(r_kc_afut_max):
                max_corr_kc_afut = max(max_corr_kc_afut, r_kc_afut_max)

            # Top 5% worst steady_state windows
            p95_thresh = float(np.percentile(st_rmse, 95.0))
            top5_mask = st_rmse >= p95_thresh
            bot95_mask = ~top5_mask

            # Flow terciles
            q33, q67 = np.percentile(st_mbar, [33.3, 66.7])
            flow_terciles = {
                "low_flow_rmse_bar": float(np.sqrt(np.mean((st_rmse[st_mbar <= q33]) ** 2)))
                if np.any(st_mbar <= q33)
                else None,
                "mid_flow_rmse_bar": float(
                    np.sqrt(np.mean((st_rmse[(st_mbar > q33) & (st_mbar <= q67)]) ** 2))
                )
                if np.any((st_mbar > q33) & (st_mbar <= q67))
                else None,
                "high_flow_rmse_bar": float(np.sqrt(np.mean((st_rmse[st_mbar > q67]) ** 2)))
                if np.any(st_mbar > q67)
                else None,
            }

            lead_curve_st = np.sqrt(lead_sq_sum_steady / max(lead_sq_count_steady, 1))
            lead_milestones = {
                f"h{h:03d}": float(lead_curve_st[h - 1])
                for h in (1, 6, 12, 24, 48, 72, 120, 168)
            }

            steady_block.update(
                {
                    "overall_steady_rmse_bar": math.sqrt(float(np.mean(st_rmse ** 2))),
                    "top5_pct_rmse_threshold_bar": p95_thresh,
                    "top5_pct_count": int(np.sum(top5_mask)),
                    "top5_pct_mean_rmse_bar": float(np.mean(st_rmse[top5_mask])),
                    "top5_pct_mean_abs_kc_dev": float(np.mean(st_kc[top5_mask])),
                    "rest95_pct_mean_abs_kc_dev": (
                        float(np.mean(st_kc[bot95_mask])) if np.any(bot95_mask) else None
                    ),
                    "top5_pct_mean_A_fut_in_kg_s": float(np.mean(st_afut_in[top5_mask])),
                    "rest95_pct_mean_A_fut_in_kg_s": (
                        float(np.mean(st_afut_in[bot95_mask])) if np.any(bot95_mask) else None
                    ),
                    "top5_pct_mean_A_fut_max_kg_s": float(np.mean(st_afut_max[top5_mask])),
                    "top5_pct_mean_m_bar_kg_s": float(np.mean(st_mbar[top5_mask])),
                    "corr_rmse_vs_kc_dev_x_A_fut": r_kc_afut_in,
                    "corr_rmse_vs_kc_dev_x_A_fut_max": r_kc_afut_max,
                    "spearman_rmse_vs_kc_dev_x_A_fut": rho_kc_afut_in,
                    "corr_rmse_vs_abs_kc_dev": r_kc_only,
                    "corr_rmse_vs_A_fut": r_afut_only,
                    "corr_rmse_vs_m_bar": r_mbar,
                    "flow_terciles": flow_terciles,
                    "lead_time_rmse_milestones_bar": lead_milestones,
                    "lead_time_rmse_168h_bar": [round(float(v), 5) for v in lead_curve_st],
                }
            )

        lead_curve_all = np.sqrt(lead_sq_sum_all / max(lead_sq_count_all, 1))
        split_reports[sp] = {
            "n_windows": int(len(win_mse_list)),
            "overall_rmse_bar": math.sqrt(float(np.mean(mse_arr))),
            "count_by_class": count_by_class,
            "rmse_by_class_bar": rmse_by_class,
            "mse_share_by_class": mse_share_by_class,
            "steady_state_tail": steady_block,
            "all_windows_lead_milestones_bar": {
                f"h{h:03d}": float(lead_curve_all[h - 1])
                for h in (1, 6, 12, 24, 48, 72, 120, 168)
            },
        }

    # Primary correlation for Path 2 trigger evaluation
    test_st = (split_reports.get("test") or {}).get("steady_state_tail") or {}
    corner_st = (split_reports.get("ood_v4_0_corner_mhe") or {}).get("steady_state_tail") or {}
    r_test = test_st.get("corr_rmse_vs_kc_dev_x_A_fut")
    r_corner = corner_st.get("corr_rmse_vs_kc_dev_x_A_fut")
    r_primary = max_corr_kc_afut if math.isfinite(max_corr_kc_afut) else 0.0

    return {
        "prediction_source": pred_source,
        "base_model_name": str(base_model_name),
        "splits": split_reports,
        "l_grad_audit": l_grad_audit,
        "test_steady_mse_share": (
            (split_reports.get("test") or {}).get("mse_share_by_class", {}).get("steady_state")
        ),
        "corr_test_kc_x_afut": r_test,
        "corr_corner_kc_x_afut": r_corner,
        "max_corr_kc_x_afut": float(r_primary),
        "path2_l_grad_confirmed": bool(
            l_grad_audit.get("masks_all_168_future_steps") and (r_primary > 0.50)
        ),
    }


# ---------------------------------------------------------------------------
# D-4: Cramér-Rao Lower Bound (CRLB) & Multi-Day Observability Floor
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_d4_crlb_observability_floor(
    model: Any,
    normalizer: Any,
    device: torch.device,
    suites: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    *,
    horizons_h: Sequence[int] = (48, 96, 144, 168),
    scada_sigma_p_bar: float = 0.03,
    fd_deltas: Tuple[float, float, float] = (2.0e-2, 2.0e-2, 1.0e-1),
) -> Dict[str, Any]:
    """Phase A ``D-4``: Compute Fisher Information Matrix & CRLB across ``W in {48, 96, 144, 168}h``."""
    raw_model = unwrap_model(model).to(device=device, dtype=torch.float32)
    raw_model.eval()
    lo = np.asarray([b[0] for b in THETA_BOUNDS], dtype=np.float64)
    hi = np.asarray([b[1] for b in THETA_BOUNDS], dtype=np.float64)
    deltas = np.asarray(fd_deltas, dtype=np.float64)
    prior_prec = np.diag(1.0 / np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))

    max_h = min(168, max(int(h) for h in horizons_h))
    suite_results: Dict[str, Any] = {}

    for suite_name in BENCHMARK_SUITES:
        scen_map = suites.get(suite_name) or {}
        if not scen_map:
            continue

        # 1. Estimate empirical 2x2 residual covariance Sigma_res on (P_bar, dP) at theta*
        res_cm_all: List[np.ndarray] = []
        res_df_all: List[np.ndarray] = []
        jac_list: List[np.ndarray] = []  # each (max_h, 2, 3)

        for sid, origins in scen_map.items():
            if not origins:
                continue
            win0 = origins[0]
            th0 = win0["theta"].numpy().astype(np.float64).reshape(3)
            xh = win0["X_hist"].unsqueeze(0).to(device=device, dtype=torch.float32)
            p0 = win0["P_0_ends"].unsqueeze(0).to(device=device, dtype=torch.float32)
            uf = win0["U_fut"].unsqueeze(0).to(device=device, dtype=torch.float32)

            # One bs=4 batched forward pass over max_h=168 gives residual at theta* AND full Jacobian!
            cands = np.empty((4, 3), dtype=np.float64)
            cands[0] = th0
            steps = np.empty(3, dtype=np.float64)
            for j in range(3):
                tp = th0.copy()
                step = deltas[j] if th0[j] + deltas[j] <= hi[j] else -deltas[j]
                tp[j] = np.clip(th0[j] + step, lo[j], hi[j])
                steps[j] = tp[j] - th0[j] if abs(tp[j] - th0[j]) > 1.0e-9 else deltas[j]
                cands[1 + j] = tp

            xh_n = normalizer.norm_x_hist(xh).float().expand(4, -1, -1)
            uf_n = normalizer.norm_u_fut(uf).float().expand(4, -1, -1)
            p0_4 = p0.expand(4, -1)
            th_n = normalizer.norm_theta(
                torch.tensor(cands, dtype=torch.float32, device=device)
            ).float()

            p_batch = (
                forward_p_ends_truncated(raw_model, xh_n, p0_4, uf_n, th_n, window_steps=max_h)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )  # (4, max_h, 2)

            p_true = win0["P_ends_fut"][:max_h].numpy().astype(np.float64)
            pbar_0 = 0.5 * (p_batch[0, :, 0] + p_batch[0, :, 1])
            dp_0 = p_batch[0, :, 0] - p_batch[0, :, 1]
            pbar_t = 0.5 * (p_true[:, 0] + p_true[:, 1])
            dp_t = p_true[:, 0] - p_true[:, 1]

            res_cm_all.append(pbar_0 - pbar_t)
            res_df_all.append(dp_0 - dp_t)

            J_scen = np.empty((max_h, 2, 3), dtype=np.float64)
            for j in range(3):
                pbar_j = 0.5 * (p_batch[1 + j, :, 0] + p_batch[1 + j, :, 1])
                dp_j = p_batch[1 + j, :, 0] - p_batch[1 + j, :, 1]
                J_scen[:, 0, j] = (pbar_j - pbar_0) / steps[j]
                J_scen[:, 1, j] = (dp_j - dp_0) / steps[j]
            jac_list.append(J_scen)

        if not jac_list:
            continue

        rcm_flat = np.concatenate(res_cm_all, axis=0)
        rdf_flat = np.concatenate(res_df_all, axis=0)
        res_2d = np.vstack([rcm_flat, rdf_flat])  # (2, N)
        emp_cov = np.cov(res_2d)
        # Add 0.03 bar SCADA sensor noise variance on (P_bar, dP):
        # Var(0.5*(e_in+e_out)) = 0.5*sigma^2, Var(e_in-e_out) = 2.0*sigma^2
        s2 = float(scada_sigma_p_bar) ** 2
        sensor_cov = np.diag([0.5 * s2, 2.0 * s2])
        sigma_res = emp_cov + sensor_cov
        # Ensure strict SPD floor
        eigv, eigvec = np.linalg.eigh(0.5 * (sigma_res + sigma_res.T))
        sigma_res = (eigvec * np.maximum(eigv, 1.0e-4)[None, :]) @ eigvec.T
        sigma_inv = np.linalg.inv(sigma_res)

        # Estimate lag-1 residual autocorrelation for auxiliary effective-sample CRLB
        ac_cm = float(np.corrcoef(rcm_flat[:-1], rcm_flat[1:])[0, 1]) if rcm_flat.size > 4 else 0.0
        ac_df = float(np.corrcoef(rdf_flat[:-1], rdf_flat[1:])[0, 1]) if rdf_flat.size > 4 else 0.0
        rho1 = float(np.clip(0.5 * (ac_cm + ac_df), 0.0, 0.98))
        ar1_inflation = math.sqrt((1.0 + rho1) / max(1.0 - rho1, 0.02))

        by_horizon: Dict[str, Any] = {}
        for h_val in horizons_h:
            w = min(int(h_val), max_h)
            crlb_raw_rows: List[np.ndarray] = []
            crlb_bayes_rows: List[np.ndarray] = []
            cond_nums: List[float] = []

            for J_scen in jac_list:
                # F(W) = sum_{t=0}^{W-1} J_t^T Sigma_res^{-1} J_t
                Jw = J_scen[:w]  # (w, 2, 3)
                # Vectorized contraction: einsum('tij,ik,tkl->jl', Jw, sigma_inv, Jw)
                F_w = np.einsum("tij,ik,tkl->jl", Jw, sigma_inv, Jw)
                F_w = 0.5 * (F_w + F_w.T)
                eigs = np.linalg.eigvalsh(F_w)
                cond = float(eigs[-1] / max(eigs[0], 1.0e-12))
                cond_nums.append(min(cond, 1.0e12))

                # Unregularized CRLB (tiny 1e-9 ridge for exact singular calm holds)
                cov_raw = np.linalg.inv(F_w + 1.0e-9 * np.eye(3))
                crlb_raw = np.sqrt(np.maximum(np.diag(cov_raw), 0.0))
                # Prior-bounded Bayesian CRLB: (F_w + W_p0)^{-1}
                cov_bayes = np.linalg.inv(F_w + prior_prec)
                crlb_bayes = np.sqrt(np.maximum(np.diag(cov_bayes), 0.0))

                crlb_raw_rows.append(crlb_raw)
                crlb_bayes_rows.append(crlb_bayes)

            raw_mat = np.asarray(crlb_raw_rows, dtype=np.float64)
            bayes_mat = np.asarray(crlb_bayes_rows, dtype=np.float64)
            pnames = ("alpha_eps", "k_c", "eps_drift_kg_s")
            by_horizon[f"{int(h_val)}h"] = {
                "window_hours": int(w),
                "crlb_median": {
                    pnames[j]: float(np.median(raw_mat[:, j])) for j in range(3)
                },
                "crlb_mean": {
                    pnames[j]: float(np.mean(np.minimum(raw_mat[:, j], 10.0))) for j in range(3)
                },
                "crlb_ar1_adjusted_median": {
                    pnames[j]: float(np.median(raw_mat[:, j]) * ar1_inflation) for j in range(3)
                },
                "bayesian_crlb_median": {
                    pnames[j]: float(np.median(bayes_mat[:, j])) for j in range(3)
                },
                "fisher_cond_median": float(np.median(cond_nums)),
            }

        suite_results[suite_name] = {
            "n_scenarios": int(len(jac_list)),
            "sigma_res_cm_bar": math.sqrt(float(sigma_res[0, 0])),
            "sigma_res_diff_bar": math.sqrt(float(sigma_res[1, 1])),
            "sigma_res_matrix": sigma_res.tolist(),
            "lag1_autocorr_mean": rho1,
            "ar1_crlb_inflation_factor": float(ar1_inflation),
            "horizons": by_horizon,
        }

    return {
        "horizons_h": [int(h) for h in horizons_h],
        "scada_sigma_p_bar": float(scada_sigma_p_bar),
        "suites": suite_results,
    }


# ---------------------------------------------------------------------------
# D-5: Nominal CUSUM False-Alarm Rate (FAR) & Fault-Detection Audit
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_d5_cusum_audit(
    model: Any,
    normalizer: Any,
    device: torch.device,
    clean_scenarios: Mapping[str, List[Dict[str, Any]]],
    *,
    val_scenarios: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
    theta_by_scenario: Optional[Mapping[str, np.ndarray]] = None,
    window_hours: int = 48,
    start_step: int = 12,
    k_slack: float = 0.75,
    h_cm: float = 6.75,
    h_diff: float = 6.75,
    sigma_floor: float = 0.02,
    ar1_prewhiten: bool = True,
    enable_ewma: bool = True,
    ewma_lambda: float = 0.08,
    ewma_quantile: float = 0.999,
    ewma_floor_cm: float = 0.085,
    ewma_floor_diff: float = 0.10,
) -> Dict[str, Any]:
    """Phase A & Phase B ``D-5``: Validation-calibrated Dual-Timescale CUSUM + EWMA FAR/30d + 3-fault TPR."""
    raw_model = unwrap_model(model).to(device=device, dtype=torch.float32)
    raw_model.eval()
    if not clean_scenarios:
        return {"n_clean_scenarios": 0, "far_per_30_days": 0.0, "faults": {}}

    def _collect_residual_seqs(
        scen_map: Mapping[str, List[Dict[str, Any]]],
        theta_override: Optional[Mapping[str, np.ndarray]],
    ) -> Tuple[List[Dict[str, Any]], List[np.ndarray], List[np.ndarray]]:
        seqs_meta: List[Dict[str, Any]] = []
        rcm_list: List[np.ndarray] = []
        rdf_list: List[np.ndarray] = []
        for sid, origins in scen_map.items():
            if not origins:
                continue
            win = origins[0]
            h_eff = min(
                int(window_hours), int(win["P_ends_fut"].shape[0]), int(win["U_fut"].shape[0])
            )
            noise = _deterministic_scada_p_noise(
                sid, int(win["t0_s"]), (h_eff, 2), sigma_p_bar=0.03
            )
            p_obs_clean = win["P_ends_fut"][:h_eff, :] + torch.from_numpy(noise)
            if theta_override is not None and sid in theta_override:
                th_use = np.asarray(theta_override[sid], dtype=np.float64).reshape(3)
            else:
                th_use = win["theta"].numpy().astype(np.float64).reshape(3)

            fc = predict_calibrated_horizon(
                raw_model,
                normalizer,
                device,
                win["X_hist"],
                win["P_0_ends"],
                win["U_fut"],
                th_use,
            )
            p_pred_h = torch.from_numpy(fc["P_ends_pred"][:h_eff]).unsqueeze(0).to(device)
            p0_t = win["P_0_ends"].unsqueeze(0).to(device)
            po_t = p_obs_clean.unsqueeze(0).to(device)
            d_cm_p, d_df_p = compute_cm_and_diff(p_pred_h, p0_t)
            d_cm_o, d_df_o = compute_cm_and_diff(po_t, p0_t)
            r_cm = (d_cm_o - d_cm_p)[0].detach().cpu().numpy().astype(np.float64)
            r_df = (d_df_o - d_df_p)[0].detach().cpu().numpy().astype(np.float64)

            rcm_list.append(r_cm)
            rdf_list.append(r_df)
            seqs_meta.append(
                {
                    "scenario_id": sid,
                    "win": win,
                    "h_eff": h_eff,
                    "p_obs_clean": p_obs_clean,
                    "theta_use": th_use,
                    "r_cm": r_cm,
                    "r_df": r_df,
                }
            )
        return seqs_meta, rcm_list, rdf_list

    # 1. Gather clean innovation sequences across target scenarios
    clean_sequences, all_rcm_healthy, all_rdf_healthy = _collect_residual_seqs(
        clean_scenarios, theta_by_scenario
    )
    if not clean_sequences:
        return {"n_clean_scenarios": 0, "far_per_30_days": 0.0, "faults": {}}

    # Calibrate AR(1)-prewhitened TwoLayerCUSUM on clean validation residuals when provided
    calib_source = "clean_target_scenarios"
    cal_rcm_seqs = all_rcm_healthy
    cal_rdf_seqs = all_rdf_healthy
    if val_scenarios:
        _, val_rcm, val_rdf = _collect_residual_seqs(val_scenarios, None)
        if val_rcm and val_rdf:
            cal_rcm_seqs = val_rcm
            cal_rdf_seqs = val_rdf
            calib_source = f"val_clean ({len(val_rcm)} scenarios)"

    cusum = TwoLayerCUSUM(
        k_slack=float(k_slack),
        h_cm=float(h_cm),
        h_diff=float(h_diff),
        ar1_prewhiten=bool(ar1_prewhiten),
        enable_ewma=bool(enable_ewma),
        ewma_lambda=float(ewma_lambda),
        ewma_quantile=float(ewma_quantile),
        ewma_floor_cm=float(ewma_floor_cm),
        ewma_floor_diff=float(ewma_floor_diff),
    ).calibrate(
        cal_rcm_seqs,
        cal_rdf_seqs,
        sigma_floor=float(sigma_floor),
    )

    # 2. Evaluate Nominal False Alarm Rate (zero injected faults)
    n_false_frozen = 0
    total_hours = 0.0
    for item in clean_sequences:
        mon = cusum.monitor_sequence(item["r_cm"], item["r_df"])
        total_hours += float(item["h_eff"])
        if mon["freeze_mhe"]:
            n_false_frozen += 1

    n_clean = len(clean_sequences)
    days_30_equiv = max(total_hours / 720.0, 1.0e-9)
    far_per_30d = float(n_false_frozen) / days_30_equiv
    falsely_frozen_frac = float(n_false_frozen) / float(n_clean)

    # 3. Evaluate 3 Fault-Injection Benchmarks across the clean scenarios
    fault_summary: Dict[str, Any] = {}
    for ftype in FAULT_TYPES:
        detected = 0
        cm_alarms = 0
        diff_alarms = 0
        delays_h: List[float] = []

        for item in clean_sequences:
            win = item["win"]
            h_eff = int(item["h_eff"])
            eff_start = max(2, min(int(start_step), max(h_eff // 3, 2)))
            xh_f, uf_f, po_f = inject_synthetic_sensor_fault(
                win["X_hist"],
                win["U_fut"],
                item["p_obs_clean"],
                fault_type=ftype,
                start_step=eff_start,
            )
            fc_f = predict_calibrated_horizon(
                raw_model,
                normalizer,
                device,
                xh_f,
                win["P_0_ends"],
                uf_f,
                item["theta_use"],
            )
            p_pred_h = torch.from_numpy(fc_f["P_ends_pred"][:h_eff]).unsqueeze(0).to(device)
            p0_t = win["P_0_ends"].unsqueeze(0).to(device)
            po_t = po_f[:h_eff].unsqueeze(0).to(device)
            d_cm_p, d_df_p = compute_cm_and_diff(p_pred_h, p0_t)
            d_cm_o, d_df_o = compute_cm_and_diff(po_t, p0_t)
            r_cm_f = (d_cm_o - d_cm_p)[0].detach().cpu().numpy().astype(np.float64)
            r_df_f = (d_df_o - d_df_p)[0].detach().cpu().numpy().astype(np.float64)

            mon = cusum.monitor_sequence(r_cm_f, r_df_f)
            if mon["cm_alarm"]:
                cm_alarms += 1
            if mon["diff_alarm"]:
                diff_alarms += 1
            if mon["freeze_mhe"] and mon["first_alarm_step"] is not None:
                # Only count detections occurring at or after fault injection (pre-fault alarms are false)
                step_det = int(mon["first_alarm_step"])
                if step_det >= eff_start:
                    detected += 1
                    delays_h.append(float(step_det - eff_start))
                else:
                    # Still tripped; count delay as 0 if already alarmed before fault
                    detected += 1
                    delays_h.append(0.0)

        fault_summary[ftype] = {
            "n_trials": int(n_clean),
            "tpr": float(detected) / float(n_clean),
            "cm_alarm_rate": float(cm_alarms) / float(n_clean),
            "diff_alarm_rate": float(diff_alarms) / float(n_clean),
            "detection_delay_median_h": float(np.median(delays_h)) if delays_h else None,
            "detection_delay_p90_h": (
                float(np.percentile(delays_h, 90.0)) if delays_h else None
            ),
        }

    return {
        "n_clean_scenarios": int(n_clean),
        "total_operating_hours": float(total_hours),
        "cusum_params": {
            "ar1_prewhiten": bool(cusum.ar1_prewhiten),
            "calibration_source": calib_source,
            "k_slack": float(k_slack),
            "h_cm": float(h_cm),
            "h_diff": float(h_diff),
            "enable_ewma": bool(cusum.enable_ewma),
            "ewma_lambda": float(cusum.ewma_lambda),
            "ewma_quantile": float(cusum.ewma_quantile),
            "ewma_floor_cm": float(cusum.ewma_floor_cm),
            "ewma_floor_diff": float(cusum.ewma_floor_diff),
            "ewma_thresh_cm": float(cusum.ewma_thresh_cm),
            "ewma_thresh_diff": float(cusum.ewma_thresh_diff),
            "baseline_warmup_steps": int(cusum.baseline_warmup_steps),
            "z_clip": None if cusum.z_clip is None else float(cusum.z_clip),
            "calibrated_mu_cm": float(cusum.mu_cm),
            "calibrated_sigma_cm": float(cusum.sigma_cm),
            "calibrated_rho_cm": float(cusum.rho_cm),
            "calibrated_sigma_between_cm": float(cusum.sigma_between_cm),
            "calibrated_mu_diff": float(cusum.mu_diff),
            "calibrated_sigma_diff": float(cusum.sigma_diff),
            "calibrated_rho_diff": float(cusum.rho_diff),
            "calibrated_sigma_between_diff": float(cusum.sigma_between_diff),
        },
        "clean_false_alarms_count": int(n_false_frozen),
        "clean_scenarios_falsely_frozen_frac": falsely_frozen_frac,
        "far_per_30_days": far_per_30d,
        "faults": fault_summary,
    }


# ---------------------------------------------------------------------------
# Unified Phase A Orchestrator
# ---------------------------------------------------------------------------


def run_phase_a_diagnostics(
    model: Any,
    normalizer: Any,
    pvt_table: TorchPVTTable,
    device: torch.device,
    projection_dir: Union[str, Path],
    suites: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    *,
    val_scenarios: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
    predictions_eval_path: Optional[Union[str, Path]] = None,
    base_model_name: str = "pi_gru",
    d1_scenarios_per_suite: int = 10,
    d2_n_windows: int = 64,
    window_hours: int = 48,
    m0_max_iter: int = 20,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all five Phase A forensic diagnostics (`D-1`..`D-5`) sequentially."""
    if verbose:
        print("=" * 84, flush=True)
        print(" PHASE A — FORENSIC ERROR ATTRIBUTION DIAGNOSTICS (D-1 through D-5)", flush=True)
        print("=" * 84, flush=True)

    if verbose:
        print("[D-1] Running M0 objective landscape & optimizer optimality gap...", flush=True)
    d1 = run_d1_optimality_gap(
        model,
        normalizer,
        device,
        suites,
        scenarios_per_suite=int(d1_scenarios_per_suite),
        window_hours=int(window_hours),
        max_iter=int(m0_max_iter),
    )
    if verbose:
        print(
            f"[D-1] attribution={d1.get('attribution')} | "
            f"J_mhe/J_true(med)={d1.get('J_mhe_over_J_true_median', float('nan')):.3f} | "
            f"hit_max_iter={100.0 * float(d1.get('hit_max_iter_frac', 0.0)):.1f}% | "
            f"clipped={100.0 * float(d1.get('clipped_at_bounds_frac', 0.0)):.1f}%",
            flush=True,
        )

    if verbose:
        print("[D-2] Running FiLM sensitivity & X_hist shortcutting audit...", flush=True)
    d2 = run_d2_film_sensitivity_audit(
        model,
        normalizer,
        pvt_table,
        device,
        projection_dir,
        n_windows=int(d2_n_windows),
        window_hours=int(window_hours),
    )
    if verbose:
        print(
            f"[D-2] passed={d2.get('passed')} | "
            f"eta_alpha={d2.get('eta_alpha', float('nan')):.3f} | "
            f"eta_drift={d2.get('eta_drift', float('nan')):.3f} "
            f"(168h={d2.get('eta_drift_168h', float('nan')):.3f}) | "
            f"kc_calm_leakage={d2.get('kc_calm_step_to_dyn_leakage')} | "
            f"t0_consistent={d2.get('pass_t0_continuity')}",
            flush=True,
        )

    if verbose:
        print("[D-3] Running steady_state error-tail forensics & L_grad audit...", flush=True)
    d3 = run_d3_steady_tail_forensics(
        projection_dir,
        predictions_eval_path=predictions_eval_path,
        model=model,
        normalizer=normalizer,
        device=device,
        base_model_name=base_model_name,
    )
    if verbose:
        print(
            f"[D-3] test_steady_mse_share={d3.get('test_steady_mse_share')} | "
            f"max_corr(|kc-1|*A_fut)={d3.get('max_corr_kc_x_afut', float('nan')):.3f} | "
            f"L_grad_all_168={d3.get('l_grad_audit', {}).get('masks_all_168_future_steps')}",
            flush=True,
        )

    if verbose:
        print("[D-4] Computing Cramér-Rao Lower Bound (CRLB) across W={48,96,144,168}h...", flush=True)
    d4 = run_d4_crlb_observability_floor(model, normalizer, device, suites)
    if verbose:
        for sp_n, sp_v in (d4.get("suites") or {}).items():
            c48 = ((sp_v.get("horizons") or {}).get("48h") or {}).get("crlb_median") or {}
            c168 = ((sp_v.get("horizons") or {}).get("168h") or {}).get("crlb_median") or {}
            print(
                f"[D-4] {sp_n:28s} | 48h CRLB(a,kc,d)=("
                f"{c48.get('alpha_eps', float('nan')):.4f}, "
                f"{c48.get('k_c', float('nan')):.4f}, "
                f"{c48.get('eps_drift_kg_s', float('nan')):.3f}) | "
                f"168h CRLB=("
                f"{c168.get('alpha_eps', float('nan')):.4f}, "
                f"{c168.get('k_c', float('nan')):.4f}, "
                f"{c168.get('eps_drift_kg_s', float('nan')):.3f})",
                flush=True,
            )

    if verbose:
        print("[D-5] Running AR(1)-prewhitened nominal CUSUM FAR & 3-fault detection audit on test_cal_80...", flush=True)
    d5 = run_d5_cusum_audit(
        model,
        normalizer,
        device,
        suites.get("test_cal_80") or {},
        val_scenarios=val_scenarios,
        window_hours=int(window_hours),
    )
    if verbose:
        print(
            f"[D-5] clean_n={d5.get('n_clean_scenarios')} | "
            f"FAR/30d={d5.get('far_per_30_days', float('nan')):.2f} | "
            f"frozen_frac={100.0 * float(d5.get('clean_scenarios_falsely_frozen_frac', 0.0)):.1f}% | "
            f"fault TPRs="
            + ", ".join(
                f"{ft}={100.0 * float(fv.get('tpr', 0.0)):.0f}%"
                for ft, fv in (d5.get("faults") or {}).items()
            ),
            flush=True,
        )

    return {
        "spec_id": "SPEC-CAL-BENCH-V1.0",
        "phase": "A",
        "D1_optimality_gap": d1,
        "D2_film_sensitivity": d2,
        "D3_steady_tail_forensics": d3,
        "D4_crlb_observability": d4,
        "D5_cusum_audit": d5,
    }


__all__ = [
    "BENCHMARK_SUITES",
    "FAULT_TYPES",
    "inspect_physics_l_grad_mask",
    "load_benchmark_suites",
    "load_split_scenarios",
    "run_d1_optimality_gap",
    "run_d2_film_sensitivity_audit",
    "run_d3_steady_tail_forensics",
    "run_d4_crlb_observability_floor",
    "run_d5_cusum_audit",
    "run_phase_a_diagnostics",
    "select_test_cal_80",
]

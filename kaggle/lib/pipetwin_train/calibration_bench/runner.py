"""Unified 3-Split Calibration Benchmark Runner & Project-Direction Decision Gate (SPEC-CAL-BENCH-V1.0).

Orchestrates:
1. Frozen Stage-B artifact discovery & strict startup verification
   (84-key train-only ``PipelineNormalizer``, 38x38 DST-I orthonormality ``< 1e-12``,
   ``TorchPVTTable`` ``m0_eos`` parity ``< 1e-4``, frozen ``float32`` ``eval()`` model).
2. Deterministic 3-suite loading (``test_cal_80``, ``ood_v4_0_corner_mhe``,
   ``ood_v4_0_functional_zeroshot``) + oracle & Gate C.4 Weymouth baselines.
3. Phase A forensic error attribution (``D-1``..``D-5``).
4. Phase B online calibration arena (``M0``..``M7``) with identical rolling-origin
   schedule, noise stream, timing harness, and ``predict_calibrated_horizon`` rollout.
5. Phase C quantitative project-direction gate (``PATH_1``..``PATH_4``) and atomic
   export of all four decision artifacts.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow.parquet as pq
import torch

from ..data_loader import (
    PipelineNormalizer,
    THETA_BOUNDS,
    THETA_PRIOR_MEAN,
    discover_projection_assets,
)
from ..engine import compute_stratified_metrics, detect_device_and_amp
from ..mhe_eval import (
    _compute_settling_time_t95_h,
    _deterministic_scada_p_noise,
)
from ..models import build_model, unwrap_model
from ..physics import DSTIReconstructor, TorchPVTTable, verify_pvt_parity
from .calibrators import (
    BaseOnlineCalibrator,
    DEFAULT_METHOD_IDS,
    DEFAULT_PRIOR_COV_DIAG,
    build_calibrator,
    normalize_method_id,
    predict_calibrated_horizon,
)
from .diagnostics import (
    BENCHMARK_SUITES,
    load_benchmark_suites,
    load_split_scenarios,
    run_d5_cusum_audit,
    run_phase_a_diagnostics,
)
from .reporting import export_benchmark_artifacts, format_leaderboard_table


# ---------------------------------------------------------------------------
# Frozen Artifact Discovery & Model Loading
# ---------------------------------------------------------------------------


def discover_frozen_stage_b_artifacts(
    *,
    checkpoint_path: Optional[Union[str, Path]] = None,
    predictions_eval_path: Optional[Union[str, Path]] = None,
    eval_scorecard_path: Optional[Union[str, Path]] = None,
    runs_dir: Optional[Union[str, Path]] = None,
    input_root: Optional[Union[str, Path]] = None,
    train_kernel_slug: str = "pipetwin-v4-1-train-pi-gru",
) -> Dict[str, Optional[Path]]:
    """Locate frozen ``checkpoint_best.pt``, ``predictions_eval.parquet``, and ``eval_scorecard.json``."""
    eff_input = Path(
        input_root if input_root is not None else os.environ.get("PIPETWIN_INPUT_ROOT", "/kaggle/input")
    )
    env_runs = os.environ.get("PIPETWIN_TRAIN_OUTPUT_DIR", "").strip()
    env_ckpt = os.environ.get("PIPETWIN_CHECKPOINT_PATH", "").strip()
    env_pred = os.environ.get("PIPETWIN_PREDICTIONS_EVAL_PATH", "").strip()
    env_sc = os.environ.get("PIPETWIN_EVAL_SCORECARD_PATH", "").strip()

    search_dirs: List[Path] = []
    if runs_dir is not None and str(runs_dir).strip():
        rd = Path(runs_dir)
        search_dirs.extend([rd, rd / "runs"])
    if env_runs:
        er = Path(env_runs)
        search_dirs.extend([er, er / "runs"])

    # Kaggle mounted upstream kernel output & local eval_runs convention
    slug = str(train_kernel_slug).strip()
    search_dirs.extend(
        [
            eff_input / slug,
            eff_input / slug / "runs",
            Path("data/projections_prod/eval_runs") / slug,
            Path("data/projections_prod/eval_runs") / slug / "runs",
        ]
    )
    # Kaggle mounts kernel_sources under /kaggle/input/notebooks/<owner>/<slug>
    # and dataset_sources under /kaggle/input/datasets/<owner>/<slug>.
    for sub_kind in ("notebooks", "datasets", "kernels"):
        sub_root = eff_input / sub_kind
        if sub_root.is_dir():
            for cand in sorted(sub_root.glob(f"*/{slug}")):
                search_dirs.extend([cand, cand / "runs"])
            for cand in sorted(sub_root.glob(slug)):
                search_dirs.extend([cand, cand / "runs"])

    # Last-resort scan for any mounted input folder matching the slug or containing runs/checkpoint_best.pt
    if eff_input.is_dir():
        for pattern in (
            f"*/{slug}",
            f"*/*/{slug}",
            f"*/{slug}/runs",
            f"*/*/{slug}/runs",
            "*/runs",
            "*/*/runs",
            "*/*/*/runs",
        ):
            for cand in sorted(eff_input.glob(pattern)):
                if cand.is_dir() and cand not in search_dirs:
                    search_dirs.append(cand)

    def _resolve_one(
        explicit: Optional[Union[str, Path]],
        env_val: str,
        filename: str,
    ) -> Optional[Path]:
        if explicit is not None and str(explicit).strip():
            p = Path(explicit)
            if not p.is_file():
                raise FileNotFoundError(f"Explicit {filename} not found: {p}")
            return p.resolve()
        if env_val:
            p = Path(env_val)
            if not p.is_file():
                raise FileNotFoundError(f"Env-specified {filename} not found: {p}")
            return p.resolve()
        for d in search_dirs:
            cand = d / filename
            if cand.is_file():
                return cand.resolve()
        return None

    return {
        "checkpoint_path": _resolve_one(checkpoint_path, env_ckpt, "checkpoint_best.pt"),
        "predictions_eval_path": _resolve_one(
            predictions_eval_path, env_pred, "predictions_eval.parquet"
        ),
        "eval_scorecard_path": _resolve_one(
            eval_scorecard_path, env_sc, "eval_scorecard.json"
        ),
    }


def load_frozen_surrogate(
    checkpoint_path: Union[str, Path],
    normalizer: PipelineNormalizer,
    dsti: DSTIReconstructor,
    pvt_table: TorchPVTTable,
    device: torch.device,
    *,
    arch_override: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load frozen Stage-B surrogate checkpoint strictly in ``float32`` ``eval()`` mode."""
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Frozen surrogate checkpoint not found: {ckpt_p}")

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    arch = str(arch_override or ckpt.get("arch") or "pi_gru")
    hparams = dict(ckpt.get("hparams") or {})
    if not hparams:
        # Fallback to packaged locked PI-GRU config if checkpoint omits hparams
        cfg_p = Path(__file__).resolve().parent.parent / "configs" / f"best_hparams_{arch}.json"
        if cfg_p.is_file():
            hparams = json.loads(cfg_p.read_text(encoding="utf-8"))

    schema_ver = str(ckpt.get("schema_version") or "")
    # Preserve exact v2.1 vs v2.2 boundary-debiasing semantics when loading frozen checkpoints
    if "drift_debias_boundary" in ckpt:
        hparams["drift_debias_boundary"] = bool(ckpt["drift_debias_boundary"])
    elif "drift_debias_boundary" not in hparams:
        if schema_ver.startswith("sml-surrogate-ckpt-v2.0") or not schema_ver:
            hparams["drift_debias_boundary"] = False
    if "hist_flow_drop_prob" in ckpt and "hist_flow_drop_prob" not in hparams:
        hparams["hist_flow_drop_prob"] = float(ckpt["hist_flow_drop_prob"])

    # Preserve exact backward compatibility for legacy v2.0/v2.2 checkpoints without mass skip
    is_v23_plus = False
    if schema_ver.startswith("sml-surrogate-ckpt-v"):
        ver_tail = schema_ver[len("sml-surrogate-ckpt-v") :]
        ver_nums: List[int] = []
        for tok in ver_tail.split("."):
            digits = "".join(ch for ch in tok if ch.isdigit())
            if digits:
                ver_nums.append(int(digits))
        is_v23_plus = tuple(ver_nums[:2]) >= (2, 3)

    if "barotropic_mass_skip" in ckpt:
        hparams["barotropic_mass_skip"] = bool(ckpt["barotropic_mass_skip"])
    elif "barotropic_mass_skip" not in hparams and not is_v23_plus:
        hparams["barotropic_mass_skip"] = False
        hparams.setdefault("hist_dp_jitter_std", 0.0)
    if "hist_dp_jitter_std" in ckpt and "hist_dp_jitter_std" not in hparams:
        hparams["hist_dp_jitter_std"] = float(ckpt["hist_dp_jitter_std"])

    model = build_model(arch, hparams, normalizer, dsti, pvt_table)
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {ckpt_p} missing 'model_state_dict' / 'state_dict'.")
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    meta = {
        "checkpoint_path": str(ckpt_p),
        "schema_version": ckpt.get("schema_version"),
        "arch": arch,
        "epoch": ckpt.get("epoch"),
        "best_epoch": ckpt.get("best_epoch"),
        "best_j_hpo": ckpt.get("best_j_hpo"),
        "eos_loss_mode": ckpt.get("eos_loss_mode"),
        "drift_debias_boundary": bool(getattr(model, "drift_debias_boundary", True)),
        "barotropic_mass_skip": bool(getattr(model, "barotropic_mass_skip", False)),
        "hist_flow_drop_prob": float(getattr(model, "hist_flow_drop_prob", 0.0)),
        "hist_dp_jitter_std": float(getattr(model, "hist_dp_jitter_std", 0.0)),
        "l_grad_mask_mode": ckpt.get("l_grad_mask_mode"),
        "l_grad_flow_tol_kg_s": ckpt.get("l_grad_flow_tol_kg_s"),
        "hparams": hparams,
    }
    return model, meta


def _build_settled_mask(t0_list: Sequence[int], is_final_list: Sequence[bool]) -> List[bool]:
    """Select settled origins (``t0_s >= 60 h``), falling back to final origin(s) on short smoke runs."""
    mask = [int(t0) >= 60 * 3600 for t0 in t0_list]
    if (not any(mask)) and is_final_list:
        mask = [bool(f) for f in is_final_list]
    return mask


def _summarize_origin_settling(
    origin_buckets: Mapping[int, Mapping[str, List[float]]],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-origin ``t0_h -> {rmse, alpha_mae, kc_mae, drift_mae}`` summary."""
    summary: Dict[str, Dict[str, Any]] = {}
    for t0_h in sorted(origin_buckets.keys()):
        b = origin_buckets[t0_h]
        mses = b.get("mse") or []
        a_errs = b.get("alpha_err") or []
        k_errs = b.get("kc_err") or []
        d_errs = b.get("drift_err") or []
        if not mses:
            continue
        summary[str(int(t0_h))] = {
            "t0_h": int(t0_h),
            "n_scenarios": int(len(mses)),
            "rmse": float(math.sqrt(float(np.mean(mses)))),
            "alpha_mae": float(np.mean(a_errs)) if a_errs else None,
            "kc_mae": float(np.mean(k_errs)) if k_errs else None,
            "drift_mae": float(np.mean(d_errs)) if d_errs else None,
        }
    return summary


def _compute_calibrated_origin_metrics(
    p_pred: np.ndarray,
    p_true: np.ndarray,
    lp_pred: np.ndarray,
    lp_true: np.ndarray,
    cal_mask: Sequence[bool],
) -> Dict[str, Any]:
    """Compute Fix 5 calibrated-origin ``rmse_cal_bar`` and relative-swing ``lp_delta_cal_rmse_t``."""
    p_p = np.asarray(p_pred, dtype=np.float64)
    p_t = np.asarray(p_true, dtype=np.float64)
    lp_p = np.asarray(lp_pred, dtype=np.float64)
    lp_t = np.asarray(lp_true, dtype=np.float64)
    if lp_p.ndim == 3 and lp_p.shape[-1] == 1:
        lp_p = lp_p[..., 0]
    if lp_t.ndim == 3 and lp_t.shape[-1] == 1:
        lp_t = lp_t[..., 0]

    mask = np.asarray(cal_mask, dtype=bool).ravel()
    if p_p.shape[0] == 0:
        return {"n_windows": 0, "rmse_bar": None, "lp_delta_rmse_t": None}
    if not bool(np.any(mask)):
        mask = np.ones(p_p.shape[0], dtype=bool)

    err_p = p_p[mask] - p_t[mask]
    rmse_cal = float(np.sqrt(np.mean(err_p * err_p)))

    lp_p_c = lp_p[mask]
    lp_t_c = lp_t[mask]
    dlp_p = lp_p_c - lp_p_c[:, 0:1]
    dlp_t = lp_t_c - lp_t_c[:, 0:1]
    dlp_err = dlp_p - dlp_t
    lp_delta_rmse_t = float(np.sqrt(np.mean(dlp_err * dlp_err)) / 1000.0)
    return {
        "n_windows": int(np.sum(mask)),
        "rmse_bar": rmse_cal,
        "lp_delta_rmse_t": lp_delta_rmse_t,
    }


# ---------------------------------------------------------------------------
# Gate C.4 Weymouth & Frozen Oracle Reference Baselines
# ---------------------------------------------------------------------------


def load_weymouth_rmse_by_split(projection_dir: Union[str, Path]) -> Dict[str, Optional[float]]:
    """Load Gate C.4 ``causal_steady_weymouth`` RMSE from ``qa_report.json`` (both layouts)."""
    qa_path = Path(projection_dir) / "qa_report.json"
    if not qa_path.is_file():
        return {}
    qa_doc = json.loads(qa_path.read_text(encoding="utf-8"))
    pillars = qa_doc.get("pillars") or {}

    splits_map: Dict[str, Any] = {}
    # Production qa_report.json layout
    pc = (pillars.get("pillar_c") or {}).get("gate_c4_causal_baselines") or {}
    if isinstance((pc.get("scorecard") or {}).get("splits"), Mapping):
        splits_map = dict(pc["scorecard"]["splits"])
    else:
        # Synthetic test fixture layout
        c_ml = ((pillars.get("C_ml_readiness") or {}).get("gates") or {}).get(
            "C.4_causal_baselines"
        ) or {}
        if isinstance(c_ml.get("splits"), Mapping):
            splits_map = dict(c_ml["splits"])

    out: Dict[str, Optional[float]] = {}
    for sp, sp_v in splits_map.items():
        val = (
            ((sp_v.get("baselines") or {}).get("causal_steady_weymouth") or {})
            .get("overall", {})
            .get("rmse_bar")
        )
        out[str(sp)] = float(val) if isinstance(val, (int, float)) and math.isfinite(float(val)) else None
    if "test" in out and "test_cal_80" not in out:
        out["test_cal_80"] = out["test"]
    return out


@torch.no_grad()
def evaluate_oracle_suites(
    model: Any,
    normalizer: Any,
    device: torch.device,
    suites: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    *,
    predictions_eval_path: Optional[Union[str, Path]] = None,
    base_model_name: str = "pi_gru",
) -> Dict[str, Dict[str, Any]]:
    """Compute frozen-surrogate Oracle (true ``theta*``) 168 h forecast metrics per suite."""
    pred_lookup: Dict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray]] = {}
    if predictions_eval_path is not None and Path(predictions_eval_path).is_file():
        tbl = pq.read_table(
            Path(predictions_eval_path),
            columns=[
                "split",
                "scenario_id",
                "t0_s",
                "model_name",
                "P_ends_pred",
                "linepack_pred_kg",
            ],
        )
        splits_c = tbl["split"].to_pylist()
        sids_c = tbl["scenario_id"].to_pylist()
        t0s_c = tbl["t0_s"].to_numpy()
        mnames_c = tbl["model_name"].to_pylist()
        p_mat = (
            tbl["P_ends_pred"]
            .combine_chunks()
            .values.to_numpy(zero_copy_only=False)
            .reshape(tbl.num_rows, -1, 2)
            .astype(np.float32)
        )
        lp_mat = (
            tbl["linepack_pred_kg"]
            .combine_chunks()
            .values.to_numpy(zero_copy_only=False)
            .reshape(tbl.num_rows, -1)
            .astype(np.float32)
        )
        for i in range(tbl.num_rows):
            if str(mnames_c[i]) == str(base_model_name):
                pred_lookup[(str(splits_c[i]), str(sids_c[i]), int(t0s_c[i]))] = (
                    p_mat[i],
                    lp_mat[i],
                )

    raw_model = unwrap_model(model).to(device=device, dtype=torch.float32)
    raw_model.eval()
    oracle_by_suite: Dict[str, Dict[str, Any]] = {}

    for suite_name, scen_map in suites.items():
        if not scen_map:
            continue
        src_split = "test" if suite_name == "test_cal_80" else suite_name
        p_pred_l: List[np.ndarray] = []
        p_true_l: List[np.ndarray] = []
        lp_pred_l: List[np.ndarray] = []
        lp_true_l: List[np.ndarray] = []
        wc_l: List[str] = []
        cal_mask_l: List[bool] = []
        t0_l: List[int] = []
        is_final_l: List[bool] = []

        for sid, origins in scen_map.items():
            n_org = len(origins)
            for k, win in enumerate(origins):
                t0 = int(win["t0_s"])
                key = (src_split, sid, t0)
                if key in pred_lookup:
                    pp, lpp = pred_lookup[key]
                else:
                    fc = predict_calibrated_horizon(
                        raw_model,
                        normalizer,
                        device,
                        win["X_hist"],
                        win["P_0_ends"],
                        win["U_fut"],
                        win["theta"].numpy().astype(np.float64),
                    )
                    pp = fc["P_ends_pred"]
                    lpp = fc["linepack_pred_kg"]
                p_pred_l.append(pp)
                p_true_l.append(win["P_ends_fut"].numpy().astype(np.float32))
                lp_pred_l.append(lpp)
                lp_true_l.append(win["linepack_kg"].numpy().astype(np.float32).ravel())
                wc_l.append(str(win["window_class"]))
                cal_mask_l.append(bool((t0 >= 24 * 3600) or (k > 0) or (n_org == 1)))
                t0_l.append(t0)
                is_final_l.append(bool(k == n_org - 1))

        p_pred_arr = np.stack(p_pred_l, axis=0)
        p_true_arr = np.stack(p_true_l, axis=0)
        lp_pred_arr = np.stack(lp_pred_l, axis=0)
        lp_true_arr = np.stack(lp_true_l, axis=0)
        oracle_m = compute_stratified_metrics(
            p_pred_arr,
            p_true_arr,
            lp_pred_arr,
            lp_true_arr,
            wc_l,
        )
        oracle_m["calibrated"] = _compute_calibrated_origin_metrics(
            p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, cal_mask_l
        )
        settled_mask_l = _build_settled_mask(t0_l, is_final_l)
        oracle_m["settled"] = _compute_calibrated_origin_metrics(
            p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, settled_mask_l
        )
        oracle_by_suite[suite_name] = oracle_m
    return oracle_by_suite


# ---------------------------------------------------------------------------
# Cached M0 OOD Reuse Helper (Optional Acceleration for Full 80-Scenario Runs)
# ---------------------------------------------------------------------------


def _try_load_cached_m0_suite(
    suite_name: str,
    scen_map: Mapping[str, List[Dict[str, Any]]],
    predictions_eval_path: Optional[Union[str, Path]],
    eval_scorecard_path: Optional[Union[str, Path]],
    base_model_name: str,
    oracle_metrics: Mapping[str, Any],
    weymouth_rmse: Optional[float],
    crlb_48h: Mapping[str, float],
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]]:
    """Reuse cached ``pi_gru_mhe`` OOD predictions & timings when 100% of suite rows match."""
    if suite_name == "test_cal_80":
        return None
    if predictions_eval_path is None or not Path(predictions_eval_path).is_file():
        return None

    mhe_name = f"{base_model_name}_mhe"
    tbl = pq.read_table(Path(predictions_eval_path))
    splits_c = tbl["split"].to_pylist()
    sids_c = tbl["scenario_id"].to_pylist()
    t0s_c = tbl["t0_s"].to_numpy()
    mnames_c = tbl["model_name"].to_pylist()
    p_mat = (
        tbl["P_ends_pred"]
        .combine_chunks()
        .values.to_numpy(zero_copy_only=False)
        .reshape(tbl.num_rows, -1, 2)
        .astype(np.float32)
    )
    lp_mat = (
        tbl["linepack_pred_kg"]
        .combine_chunks()
        .values.to_numpy(zero_copy_only=False)
        .reshape(tbl.num_rows, -1)
        .astype(np.float32)
    )
    a_c = tbl["alpha_eps_hat"].to_pylist()
    k_c = tbl["k_c_hat"].to_pylist()
    d_c = tbl["eps_drift_hat"].to_pylist()

    cached_rows: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for i in range(tbl.num_rows):
        if str(mnames_c[i]) == mhe_name and str(splits_c[i]) == suite_name:
            if a_c[i] is None or k_c[i] is None or d_c[i] is None:
                continue
            cached_rows[(str(sids_c[i]), int(t0s_c[i]))] = {
                "P_ends_pred": p_mat[i],
                "linepack_pred_kg": lp_mat[i],
                "theta_hat": np.array([float(a_c[i]), float(k_c[i]), float(d_c[i])], dtype=np.float64),
            }

    # Verify complete exact coverage of every (sid, t0_s) in scen_map
    expected_keys = [(sid, int(w["t0_s"])) for sid, orgs in scen_map.items() for w in orgs]
    if not expected_keys or not all(k in cached_rows for k in expected_keys):
        return None

    # Read cached latency & iter stats from eval_scorecard.json if available;
    # refuse M0 reuse if Stage-B used a non-M0 calibrator (e.g. v2.2 M6_huber).
    sc_split: Dict[str, Any] = {}
    if eval_scorecard_path is not None and Path(eval_scorecard_path).is_file():
        sc = json.loads(Path(eval_scorecard_path).read_text(encoding="utf-8"))
        mhe_bench_meta = sc.get("mhe_benchmark") or {}
        cached_method = str(mhe_bench_meta.get("calibrator_method") or "M0").strip().upper()
        if cached_method != "M0":
            return None
        sc_split = (mhe_bench_meta.get("splits") or {}).get(suite_name) or {}

    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    final_errs: List[np.ndarray] = []
    t95_list: List[Tuple[float, float, float]] = []
    smooth_diffs: List[np.ndarray] = []
    kc_steady_deltas: List[float] = []
    final_theta_by_sid: Dict[str, np.ndarray] = {}

    p_pred_l: List[np.ndarray] = []
    p_true_l: List[np.ndarray] = []
    lp_pred_l: List[np.ndarray] = []
    lp_true_l: List[np.ndarray] = []
    wc_l: List[str] = []
    cal_mask_l: List[bool] = []
    t0_l: List[int] = []
    is_final_l: List[bool] = []
    origin_buckets: Dict[int, Dict[str, List[float]]] = {}
    pred_records: List[Dict[str, Any]] = []

    export_model_name = f"{base_model_name}_m0_lbfgs_baseline"
    for sid, origins in scen_map.items():
        theta_true = origins[0]["theta"].numpy().astype(np.float64).reshape(3)
        theta_traj: List[np.ndarray] = []
        times_h: List[float] = []
        n_org = len(origins)
        for idx, win in enumerate(origins):
            t0 = int(win["t0_s"])
            t0_h = int(t0 // 3600)
            times_h.append(t0 / 3600.0)
            c_rec = cached_rows[(sid, t0)]
            th_hat = c_rec["theta_hat"]
            theta_traj.append(th_hat)
            if idx > 0:
                step_delta = th_hat - theta_traj[idx - 1]
                smooth_diffs.append(np.abs(step_delta))
                if str(win["window_class"]) == "steady_state":
                    kc_steady_deltas.append(float(step_delta[1]))
            p_true_k = win["P_ends_fut"].numpy().astype(np.float32)
            p_pred_l.append(c_rec["P_ends_pred"])
            p_true_l.append(p_true_k)
            lp_pred_l.append(c_rec["linepack_pred_kg"])
            lp_true_l.append(win["linepack_kg"].numpy().astype(np.float32).ravel())
            wc_l.append(str(win["window_class"]))
            cal_mask_l.append(bool((t0 >= 24 * 3600) or (idx > 0) or (n_org == 1)))
            t0_l.append(t0)
            is_final_l.append(bool(idx == n_org - 1))

            b_ent = origin_buckets.setdefault(
                t0_h, {"mse": [], "alpha_err": [], "kc_err": [], "drift_err": []}
            )
            err_k = np.abs(th_hat - theta_true)
            b_ent["mse"].append(
                float(np.mean((c_rec["P_ends_pred"].astype(np.float64) - p_true_k.astype(np.float64)) ** 2))
            )
            b_ent["alpha_err"].append(float(err_k[0]))
            b_ent["kc_err"].append(float(err_k[1]))
            b_ent["drift_err"].append(float(err_k[2]))

            pred_records.append(
                {
                    "scenario_id": sid,
                    "t0_s": t0,
                    "split": suite_name,
                    "window_class": str(win["window_class"]),
                    "model_name": export_model_name,
                    "P_ends_pred": c_rec["P_ends_pred"],
                    "linepack_pred_kg": c_rec["linepack_pred_kg"],
                    "alpha_eps_hat": float(th_hat[0]),
                    "k_c_hat": float(th_hat[1]),
                    "eps_drift_hat": float(th_hat[2]),
                }
            )
        final_theta_by_sid[sid] = theta_traj[-1].copy()
        final_errs.append(theta_traj[-1] - theta_true)
        t95_list.append(
            _compute_settling_time_t95_h(
                times_h, np.stack(theta_traj, axis=0), theta_true, prior_np
            )
        )

    p_pred_arr = np.stack(p_pred_l, axis=0)
    p_true_arr = np.stack(p_true_l, axis=0)
    lp_pred_arr = np.stack(lp_pred_l, axis=0)
    lp_true_arr = np.stack(lp_true_l, axis=0)
    fc_metrics = compute_stratified_metrics(
        p_pred_arr,
        p_true_arr,
        lp_pred_arr,
        lp_true_arr,
        wc_l,
    )
    cal_metrics = _compute_calibrated_origin_metrics(
        p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, cal_mask_l
    )
    settled_mask_l = _build_settled_mask(t0_l, is_final_l)
    settled_metrics = _compute_calibrated_origin_metrics(
        p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, settled_mask_l
    )
    lat_sc = sc_split.get("latency_ms") or {}
    it_sc = sc_split.get("lbfgs_iterations") or {}
    row = _assemble_leaderboard_row(
        method_id="M0",
        method_name="lbfgs_baseline",
        suite_name=suite_name,
        n_scenarios=len(scen_map),
        final_err_mat=np.stack(final_errs, axis=0),
        t95_mat=np.asarray(t95_list, dtype=np.float64),
        smooth_diffs=smooth_diffs,
        kc_steady_deltas=kc_steady_deltas,
        fc_metrics=fc_metrics,
        cal_metrics=cal_metrics,
        settled_metrics=settled_metrics,
        oracle_metrics=oracle_metrics,
        weymouth_rmse=weymouth_rmse,
        crlb_48h=crlb_48h,
        cold_ms=[float(lat_sc.get("cold_start_mean", float("nan")))] if lat_sc else [],
        warm_ms=[float(lat_sc.get("warm_start_mean", float("nan")))] if lat_sc else [],
        cold_p95_override=lat_sc.get("cold_start_p95"),
        warm_p95_override=lat_sc.get("warm_start_p95"),
        iters_list=[float(it_sc.get("warm_start_mean", float("nan")))] if it_sc else [],
        fwd_passes_list=[],
        converged_flags=[],
    )
    row["cached_from_stage_b"] = True
    row["_origin_settling_summary"] = _summarize_origin_settling(origin_buckets)
    return row, pred_records, final_theta_by_sid


# ---------------------------------------------------------------------------
# Phase B Single-Method Rolling Evaluation Loop
# ---------------------------------------------------------------------------


def _assemble_leaderboard_row(
    *,
    method_id: str,
    method_name: str,
    suite_name: str,
    n_scenarios: int,
    final_err_mat: np.ndarray,
    t95_mat: np.ndarray,
    smooth_diffs: Sequence[np.ndarray],
    kc_steady_deltas: Sequence[float],
    fc_metrics: Mapping[str, Any],
    oracle_metrics: Mapping[str, Any],
    weymouth_rmse: Optional[float],
    crlb_48h: Mapping[str, float],
    cold_ms: Sequence[float],
    warm_ms: Sequence[float],
    iters_list: Sequence[float],
    fwd_passes_list: Sequence[float],
    converged_flags: Sequence[bool],
    cal_metrics: Optional[Mapping[str, Any]] = None,
    settled_metrics: Optional[Mapping[str, Any]] = None,
    cold_p95_override: Optional[float] = None,
    warm_p95_override: Optional[float] = None,
) -> Dict[str, Any]:
    ov = fc_metrics.get("overall") or {}
    st = fc_metrics.get("steady_state") or {}
    ml = fc_metrics.get("mild_transient") or {}
    hv = fc_metrics.get("heavy_transient") or {}
    or_ov = oracle_metrics.get("overall") or {}
    or_cal = oracle_metrics.get("calibrated") or or_ov
    or_set = oracle_metrics.get("settled") or or_cal
    cm_in = cal_metrics or {}
    sm_in = settled_metrics or {}

    rmse_bar = ov.get("rmse_bar")
    rmse_cal_bar = cm_in.get("rmse_bar") if cm_in.get("rmse_bar") is not None else rmse_bar
    rmse_settled_bar = sm_in.get("rmse_bar") if sm_in.get("rmse_bar") is not None else rmse_cal_bar
    lp_delta_cal_rmse_t = cm_in.get("lp_delta_rmse_t")
    lp_delta_settled_rmse_t = (
        sm_in.get("lp_delta_rmse_t")
        if sm_in.get("lp_delta_rmse_t") is not None
        else lp_delta_cal_rmse_t
    )
    oracle_rmse = or_ov.get("rmse_bar")
    oracle_cal_rmse = or_cal.get("rmse_bar") if or_cal.get("rmse_bar") is not None else oracle_rmse
    oracle_settled_rmse = (
        or_set.get("rmse_bar") if or_set.get("rmse_bar") is not None else oracle_cal_rmse
    )

    pct_vs_weym = None
    if (
        isinstance(rmse_bar, (int, float))
        and isinstance(weymouth_rmse, (int, float))
        and math.isfinite(float(rmse_bar))
        and math.isfinite(float(weymouth_rmse))
        and float(weymouth_rmse) > 1.0e-12
    ):
        pct_vs_weym = 100.0 * (float(weymouth_rmse) - float(rmse_bar)) / float(weymouth_rmse)

    deg_ratio = None
    if (
        isinstance(rmse_bar, (int, float))
        and isinstance(oracle_rmse, (int, float))
        and math.isfinite(float(rmse_bar))
        and math.isfinite(float(oracle_rmse))
        and float(oracle_rmse) > 1.0e-12
    ):
        deg_ratio = float(rmse_bar) / float(oracle_rmse)

    deg_cal = None
    if (
        isinstance(rmse_cal_bar, (int, float))
        and isinstance(oracle_cal_rmse, (int, float))
        and math.isfinite(float(rmse_cal_bar))
        and math.isfinite(float(oracle_cal_rmse))
        and float(oracle_cal_rmse) > 1.0e-12
    ):
        deg_cal = float(rmse_cal_bar) / float(oracle_cal_rmse)

    deg_settled = None
    if (
        isinstance(rmse_settled_bar, (int, float))
        and isinstance(oracle_settled_rmse, (int, float))
        and math.isfinite(float(rmse_settled_bar))
        and math.isfinite(float(oracle_settled_rmse))
        and float(oracle_settled_rmse) > 1.0e-12
    ):
        deg_settled = float(rmse_settled_bar) / float(oracle_settled_rmse)

    alpha_mae = float(np.mean(np.abs(final_err_mat[:, 0])))
    kc_mae = float(np.mean(np.abs(final_err_mat[:, 1])))
    drift_mae = float(np.mean(np.abs(final_err_mat[:, 2])))

    def _safe_ratio(mae_val: float, crlb_val: Optional[float]) -> Optional[float]:
        if crlb_val is None or not math.isfinite(float(crlb_val)) or float(crlb_val) <= 1.0e-12:
            return None
        return float(mae_val) / float(crlb_val)

    smooth_mat = (
        np.asarray(smooth_diffs, dtype=np.float64)
        if smooth_diffs
        else np.zeros((1, 3), dtype=np.float64)
    )

    cold_arr = np.asarray([x for x in cold_ms if math.isfinite(float(x))], dtype=np.float64)
    warm_arr = np.asarray([x for x in warm_ms if math.isfinite(float(x))], dtype=np.float64)
    it_arr = np.asarray([x for x in iters_list if math.isfinite(float(x))], dtype=np.float64)
    fwd_arr = np.asarray([x for x in fwd_passes_list if math.isfinite(float(x))], dtype=np.float64)

    return {
        "method_id": str(method_id),
        "method_name": str(method_name),
        "split": str(suite_name),
        "n_scenarios": int(n_scenarios),
        "n_windows": int(ov.get("n_windows") or 0),
        # Parameter Identification
        "alpha_mae": alpha_mae,
        "alpha_rmse": float(np.sqrt(np.mean(final_err_mat[:, 0] ** 2))),
        "alpha_bias": float(np.mean(final_err_mat[:, 0])),
        "kc_mae": kc_mae,
        "kc_rmse": float(np.sqrt(np.mean(final_err_mat[:, 1] ** 2))),
        "kc_steady_drift_std": (
            float(np.std(kc_steady_deltas)) if kc_steady_deltas else 0.0
        ),
        "drift_mae": drift_mae,
        "drift_rmse": float(np.sqrt(np.mean(final_err_mat[:, 2] ** 2))),
        "alpha_crlb_ratio": _safe_ratio(alpha_mae, crlb_48h.get("alpha_eps")),
        "kc_crlb_ratio": _safe_ratio(kc_mae, crlb_48h.get("k_c")),
        "drift_crlb_ratio": _safe_ratio(drift_mae, crlb_48h.get("eps_drift_kg_s")),
        # Convergence Dynamics
        "t95_alpha_median_h": float(np.median(t95_mat[:, 0])),
        "t95_kc_median_h": float(np.median(t95_mat[:, 1])),
        "t95_drift_median_h": float(np.median(t95_mat[:, 2])),
        "smoothness_alpha": float(np.mean(smooth_mat[:, 0])),
        "smoothness_kc": float(np.mean(smooth_mat[:, 1])),
        "smoothness_drift": float(np.mean(smooth_mat[:, 2])),
        # Calibrated 168h Forecast
        "rmse_bar": float(rmse_bar) if rmse_bar is not None else None,
        "rmse_cal_bar": float(rmse_cal_bar) if rmse_cal_bar is not None else None,
        "rmse_settled_bar": float(rmse_settled_bar) if rmse_settled_bar is not None else None,
        "mae_bar": float(ov["mae_bar"]) if ov.get("mae_bar") is not None else None,
        "p95_bar": float(ov["p95_bar"]) if ov.get("p95_bar") is not None else None,
        "lp_rmse_t": float(ov["linepack_rmse_t"]) if ov.get("linepack_rmse_t") is not None else None,
        "lp_delta_cal_rmse_t": (
            float(lp_delta_cal_rmse_t) if lp_delta_cal_rmse_t is not None else None
        ),
        "lp_delta_settled_rmse_t": (
            float(lp_delta_settled_rmse_t) if lp_delta_settled_rmse_t is not None else None
        ),
        "steady_state_rmse_bar": float(st["rmse_bar"]) if st.get("rmse_bar") is not None else None,
        "mild_transient_rmse_bar": float(ml["rmse_bar"]) if ml.get("rmse_bar") is not None else None,
        "heavy_transient_rmse_bar": float(hv["rmse_bar"]) if hv.get("rmse_bar") is not None else None,
        "oracle_rmse_bar": float(oracle_rmse) if oracle_rmse is not None else None,
        "oracle_settled_rmse_bar": (
            float(oracle_settled_rmse) if oracle_settled_rmse is not None else None
        ),
        "weymouth_rmse_bar": float(weymouth_rmse) if weymouth_rmse is not None else None,
        "pct_vs_weymouth": pct_vs_weym,
        "oracle_degradation_ratio": deg_ratio,
        "deg_all": deg_ratio,
        "deg_cal": deg_cal,
        "deg_settled": deg_settled,
        # Computational Efficiency
        "cold_p50_ms": float(np.percentile(cold_arr, 50.0)) if cold_arr.size else None,
        "cold_p95_ms": (
            float(cold_p95_override)
            if cold_p95_override is not None
            else (float(np.percentile(cold_arr, 95.0)) if cold_arr.size else None)
        ),
        "warm_p50_ms": float(np.percentile(warm_arr, 50.0)) if warm_arr.size else None,
        "warm_p95_ms": (
            float(warm_p95_override)
            if warm_p95_override is not None
            else (float(np.percentile(warm_arr, 95.0)) if warm_arr.size else None)
        ),
        "mean_iters": float(np.mean(it_arr)) if it_arr.size else None,
        "mean_fwd_passes": float(np.mean(fwd_arr)) if fwd_arr.size else None,
        "convergence_rate_pct": (
            100.0 * float(np.mean(converged_flags)) if converged_flags else None
        ),
        # Anomaly Resilience (populated for winning method or D-5 baseline)
        "cusum_far_30d": None,
        "cusum_step_bias_tpr": None,
        "cusum_stuck_p_tpr": None,
        "cusum_stuck_t_tpr": None,
        "cusum_delay_median_h": None,
    }


def evaluate_calibrator_on_suite(
    calibrator: BaseOnlineCalibrator,
    model: Any,
    normalizer: Any,
    device: torch.device,
    suite_name: str,
    scen_map: Mapping[str, List[Dict[str, Any]]],
    *,
    oracle_metrics: Mapping[str, Any],
    weymouth_rmse: Optional[float],
    crlb_48h: Mapping[str, float],
    base_model_name: str = "pi_gru",
    collect_predictions: bool = True,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Run one ``BaseOnlineCalibrator`` strictly causally over all scenarios in ``suite_name``."""
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))
    w_cap = int(calibrator.window_hours)
    export_model_name = f"{base_model_name}_{calibrator.method_id.lower()}_{calibrator.name}"

    final_errs: List[np.ndarray] = []
    t95_list: List[Tuple[float, float, float]] = []
    smooth_diffs: List[np.ndarray] = []
    kc_steady_deltas: List[float] = []
    cold_ms: List[float] = []
    warm_ms: List[float] = []
    iters_list: List[float] = []
    fwd_passes_list: List[float] = []
    converged_flags: List[bool] = []
    final_theta_by_sid: Dict[str, np.ndarray] = {}

    p_pred_l: List[np.ndarray] = []
    p_true_l: List[np.ndarray] = []
    lp_pred_l: List[np.ndarray] = []
    lp_true_l: List[np.ndarray] = []
    wc_l: List[str] = []
    cal_mask_l: List[bool] = []
    t0_l: List[int] = []
    is_final_l: List[bool] = []
    origin_buckets: Dict[int, Dict[str, List[float]]] = {}
    pred_records: List[Dict[str, Any]] = []

    t_suite_0 = time.perf_counter()
    n_scen = len(scen_map)

    for scen_idx, (sid, origins) in enumerate(scen_map.items(), start=1):
        if not origins:
            continue
        theta_true = origins[0]["theta"].numpy().astype(np.float64).reshape(3)
        calibrator.reset(prior_np, cov_prior)
        theta_curr = prior_np.copy()
        theta_traj: List[np.ndarray] = []
        times_h: List[float] = []
        did_cold = False
        n_org = len(origins)

        for k, win_k in enumerate(origins):
            t0_k = int(win_k["t0_s"])
            t0_h = int(t0_k // 3600)
            times_h.append(t0_k / 3600.0)

            anc_idx: Optional[int] = None
            anc_h = 0
            for j in range(k):
                dh = (t0_k - int(origins[j]["t0_s"])) // 3600
                if 0 < dh <= w_cap and dh > anc_h:
                    anc_h = int(dh)
                    anc_idx = j

            prev_theta = theta_curr.copy()
            if anc_idx is not None:
                win_anc = origins[anc_idx]
                noise = _deterministic_scada_p_noise(
                    sid, int(win_anc["t0_s"]), (anc_h, 2), sigma_p_bar=0.03
                )
                p_obs_past = win_anc["P_ends_fut"][:anc_h, :] + torch.from_numpy(noise)
                a_tau_past = max(float(origins[m]["a_tau"]) for m in range(anc_idx, k + 1))

                is_cold = not did_cold
                step_res = calibrator.update(
                    win_anc["X_hist"],
                    win_anc["P_0_ends"],
                    win_anc["U_fut"],
                    p_obs_past,
                    a_tau_past,
                    is_cold_start=is_cold,
                )
                theta_curr = np.asarray(step_res.theta_hat, dtype=np.float64).reshape(3)
                did_cold = True

                if is_cold:
                    cold_ms.append(float(step_res.wall_ms))
                else:
                    warm_ms.append(float(step_res.wall_ms))
                iters_list.append(float(step_res.n_iter))
                fwd_passes_list.append(float(step_res.n_forward_passes))
                converged_flags.append(bool(step_res.converged))
            elif n_org == 1:
                h_fb = min(w_cap, int(win_k["P_ends_fut"].shape[0]))
                noise = _deterministic_scada_p_noise(sid, t0_k, (h_fb, 2), sigma_p_bar=0.03)
                p_obs_fb = win_k["P_ends_fut"][:h_fb, :] + torch.from_numpy(noise)
                step_res = calibrator.update(
                    win_k["X_hist"],
                    win_k["P_0_ends"],
                    win_k["U_fut"],
                    p_obs_fb,
                    float(win_k["a_tau"]),
                    is_cold_start=True,
                )
                theta_curr = np.asarray(step_res.theta_hat, dtype=np.float64).reshape(3)
                did_cold = True
                cold_ms.append(float(step_res.wall_ms))
                iters_list.append(float(step_res.n_iter))
                fwd_passes_list.append(float(step_res.n_forward_passes))
                converged_flags.append(bool(step_res.converged))

            if k > 0:
                step_delta = theta_curr - prev_theta
                smooth_diffs.append(np.abs(step_delta))
                if str(win_k["window_class"]) == "steady_state":
                    kc_steady_deltas.append(float(step_delta[1]))

            theta_traj.append(theta_curr.copy())

            fc = predict_calibrated_horizon(
                model,
                normalizer,
                device,
                win_k["X_hist"],
                win_k["P_0_ends"],
                win_k["U_fut"],
                theta_curr,
            )
            p_true_k = win_k["P_ends_fut"].numpy().astype(np.float32)
            p_pred_l.append(fc["P_ends_pred"])
            p_true_l.append(p_true_k)
            lp_pred_l.append(fc["linepack_pred_kg"])
            lp_true_l.append(win_k["linepack_kg"].numpy().astype(np.float32).ravel())
            wc_l.append(str(win_k["window_class"]))
            cal_mask_l.append(bool((t0_k >= 24 * 3600) or (k > 0) or (n_org == 1)))
            t0_l.append(t0_k)
            is_final_l.append(bool(k == n_org - 1))

            b_ent = origin_buckets.setdefault(
                t0_h, {"mse": [], "alpha_err": [], "kc_err": [], "drift_err": []}
            )
            err_k = np.abs(theta_curr - theta_true)
            b_ent["mse"].append(
                float(np.mean((fc["P_ends_pred"].astype(np.float64) - p_true_k.astype(np.float64)) ** 2))
            )
            b_ent["alpha_err"].append(float(err_k[0]))
            b_ent["kc_err"].append(float(err_k[1]))
            b_ent["drift_err"].append(float(err_k[2]))

            if collect_predictions:
                pred_records.append(
                    {
                        "scenario_id": sid,
                        "t0_s": int(t0_k),
                        "split": str(suite_name),
                        "window_class": str(win_k["window_class"]),
                        "model_name": export_model_name,
                        "P_ends_pred": fc["P_ends_pred"],
                        "linepack_pred_kg": fc["linepack_pred_kg"],
                        "alpha_eps_hat": float(theta_curr[0]),
                        "k_c_hat": float(theta_curr[1]),
                        "eps_drift_hat": float(theta_curr[2]),
                    }
                )

        final_theta_by_sid[sid] = theta_curr.copy()
        final_errs.append(theta_curr - theta_true)
        t95_list.append(
            _compute_settling_time_t95_h(
                times_h, np.stack(theta_traj, axis=0), theta_true, prior_np
            )
        )

    p_pred_arr = np.stack(p_pred_l, axis=0)
    p_true_arr = np.stack(p_true_l, axis=0)
    lp_pred_arr = np.stack(lp_pred_l, axis=0)
    lp_true_arr = np.stack(lp_true_l, axis=0)
    fc_metrics = compute_stratified_metrics(
        p_pred_arr,
        p_true_arr,
        lp_pred_arr,
        lp_true_arr,
        wc_l,
    )
    cal_metrics = _compute_calibrated_origin_metrics(
        p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, cal_mask_l
    )
    settled_mask_l = _build_settled_mask(t0_l, is_final_l)
    settled_metrics = _compute_calibrated_origin_metrics(
        p_pred_arr, p_true_arr, lp_pred_arr, lp_true_arr, settled_mask_l
    )
    row = _assemble_leaderboard_row(
        method_id=calibrator.method_id,
        method_name=calibrator.name,
        suite_name=suite_name,
        n_scenarios=n_scen,
        final_err_mat=np.stack(final_errs, axis=0),
        t95_mat=np.asarray(t95_list, dtype=np.float64),
        smooth_diffs=smooth_diffs,
        kc_steady_deltas=kc_steady_deltas,
        fc_metrics=fc_metrics,
        cal_metrics=cal_metrics,
        settled_metrics=settled_metrics,
        oracle_metrics=oracle_metrics,
        weymouth_rmse=weymouth_rmse,
        crlb_48h=crlb_48h,
        cold_ms=cold_ms,
        warm_ms=warm_ms,
        iters_list=iters_list,
        fwd_passes_list=fwd_passes_list,
        converged_flags=converged_flags,
    )
    row["_origin_settling_summary"] = _summarize_origin_settling(origin_buckets)
    if verbose:
        print(
            f"[{calibrator.method_id:<8} {calibrator.name:<28}] {suite_name:<28} | "
            f"RMSEs={row['rmse_settled_bar']:.4f} bar (degS={row['deg_settled'] or float('nan'):.2f}x, "
            f"RMSEc={row['rmse_cal_bar']:.4f}) | "
            f"aMAE={row['alpha_mae']:.4f}, kMAE={row['kc_mae']:.4f}, dMAE={row['drift_mae']:.3f} | "
            f"warm_p50={row['warm_p50_ms'] if row['warm_p50_ms'] is not None else float('nan'):.1f}ms | "
            f"{time.perf_counter() - t_suite_0:.1f}s",
            flush=True,
        )
    return row, pred_records, final_theta_by_sid


def _run_m4_window_ablation(
    model: Any,
    normalizer: Any,
    pvt_table: TorchPVTTable,
    device: torch.device,
    suites: Mapping[str, Mapping[str, List[Dict[str, Any]]]],
    *,
    horizons_h: Sequence[int] = (48, 72, 96),
    max_scenarios: int = 20,
) -> Dict[str, Any]:
    """Explicit ``W in {48h, 72h, 96h}`` single-shot horizon ablation on ``origins[0]``."""
    prior_np = np.asarray(THETA_PRIOR_MEAN, dtype=np.float64)
    cov_prior = np.diag(np.asarray(DEFAULT_PRIOR_COV_DIAG, dtype=np.float64))
    out: Dict[str, Any] = {}

    for suite_name in BENCHMARK_SUITES:
        scen_map = suites.get(suite_name) or {}
        sids = list(scen_map.keys())[: int(max_scenarios)]
        if not sids:
            continue
        suite_ab: Dict[str, Any] = {}
        for w_h in horizons_h:
            cal = build_calibrator(
                "M4",
                model,
                normalizer,
                device,
                pvt_table=pvt_table,
                window_hours=int(w_h),
            )
            errs: List[np.ndarray] = []
            lat_ms: List[float] = []
            for sid in sids:
                win0 = scen_map[sid][0]
                th_true = win0["theta"].numpy().astype(np.float64).reshape(3)
                h_eff = min(int(w_h), int(win0["P_ends_fut"].shape[0]))
                noise = _deterministic_scada_p_noise(
                    sid, int(win0["t0_s"]), (h_eff, 2), sigma_p_bar=0.03
                )
                p_obs = win0["P_ends_fut"][:h_eff, :] + torch.from_numpy(noise)
                cal.reset(prior_np, cov_prior)
                res = cal.update(
                    win0["X_hist"],
                    win0["P_0_ends"],
                    win0["U_fut"],
                    p_obs,
                    float(win0["a_tau"]),
                    is_cold_start=True,
                )
                errs.append(res.theta_hat - th_true)
                lat_ms.append(float(res.wall_ms))
            err_mat = np.stack(errs, axis=0)
            suite_ab[f"{int(w_h)}h"] = {
                "window_hours": int(w_h),
                "n_scenarios": len(sids),
                "alpha_mae": float(np.mean(np.abs(err_mat[:, 0]))),
                "kc_mae": float(np.mean(np.abs(err_mat[:, 1]))),
                "drift_mae": float(np.mean(np.abs(err_mat[:, 2]))),
                "latency_p50_ms": float(np.median(lat_ms)),
            }
        out[suite_name] = suite_ab
    return out


# ---------------------------------------------------------------------------
# Phase C: Quantitative Project-Direction Decision Matrix (SPEC-CAL-BENCH-V1.0 §6)
# ---------------------------------------------------------------------------


def evaluate_decision_gate(
    phase_a: Mapping[str, Any],
    leaderboard_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Phase A + Phase B outputs against Section 6 gates & Wave-2 Go/No-Go criteria."""
    d1 = phase_a.get("D1_optimality_gap") or {}
    d2 = phase_a.get("D2_film_sensitivity") or {}
    d3 = phase_a.get("D3_steady_tail_forensics") or {}
    d4 = phase_a.get("D4_crlb_observability") or {}
    d5 = phase_a.get("D5_cusum_audit") or {}

    # Index leaderboard by method_id -> split -> row
    by_method: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in leaderboard_rows:
        mid = str(row["method_id"])
        by_method.setdefault(mid, {})[str(row["split"])] = row

    def _safe_float(val: Any, default: float = float("inf")) -> float:
        if val is None or not isinstance(val, (int, float, np.floating)):
            return default
        vf = float(val)
        return vf if math.isfinite(vf) else default

    # Select winning candidate among M2..M7 (incl. M6_huber, M6_iukf; fallback to all methods if absent)
    candidates = [
        m
        for m in ("M2", "M3", "M4", "M5", "M6", "M6_huber", "M6_iukf", "M7")
        if m in by_method
    ]
    if not candidates:
        candidates = sorted(by_method.keys())

    def _cal_or_pooled(row: Mapping[str, Any], cal_key: str, pool_key: str) -> Any:
        v = row.get(cal_key)
        return v if v is not None else row.get(pool_key)

    def _settled_cal_or_pooled(row: Mapping[str, Any], set_key: str, cal_key: str, pool_key: str) -> Any:
        v = row.get(set_key)
        if v is not None:
            return v
        return _cal_or_pooled(row, cal_key, pool_key)

    def _composite_score(mid: str) -> float:
        sp_map = by_method[mid]
        r_test = _safe_float(
            _settled_cal_or_pooled(sp_map.get("test_cal_80") or {}, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar"),
            10.0,
        )
        r_corn = _safe_float(
            _settled_cal_or_pooled(
                sp_map.get("ood_v4_0_corner_mhe") or {}, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar"
            ),
            10.0,
        )
        r_func = _safe_float(
            _settled_cal_or_pooled(
                sp_map.get("ood_v4_0_functional_zeroshot") or {},
                "rmse_settled_bar",
                "rmse_cal_bar",
                "rmse_bar",
            ),
            10.0,
        )
        a_mae = np.mean(
            [_safe_float((sp_map.get(s) or {}).get("alpha_mae"), 1.0) for s in BENCHMARK_SUITES if s in sp_map]
        )
        d_mae = np.mean(
            [_safe_float((sp_map.get(s) or {}).get("drift_mae"), 3.0) for s in BENCHMARK_SUITES if s in sp_map]
        )
        return float(r_test + r_func + 0.5 * r_corn + 0.5 * a_mae + 0.1 * d_mae)

    # First check if any candidate passes all PATH 1 gates (calibrated-origin + settled-origin gates)
    eta_alpha = _safe_float(d2.get("eta_alpha"), 0.0)
    eta_drift = _safe_float(d2.get("eta_drift"), 0.0)
    t0_consistent = bool(d2.get("pass_t0_continuity", True))
    d2_sens_pass = bool((eta_alpha >= 0.75) and (eta_drift >= 0.75) and t0_consistent)

    path1_checks_by_method: Dict[str, Dict[str, Any]] = {}
    path1_passers: List[str] = []

    for mid in candidates:
        sp_map = by_method[mid]
        r_t = sp_map.get("test_cal_80") or {}
        r_f = sp_map.get("ood_v4_0_functional_zeroshot") or {}
        r_c = sp_map.get("ood_v4_0_corner_mhe") or {}

        warm_lat_vals = [
            _safe_float(sp_map[s].get("warm_p50_ms"), float("inf"))
            for s in BENCHMARK_SUITES
            if s in sp_map and sp_map[s].get("warm_p50_ms") is not None
        ]
        warm_p50_max = max(warm_lat_vals) if warm_lat_vals else float("inf")

        deg_t_cal = _cal_or_pooled(r_t, "deg_cal", "oracle_degradation_ratio")
        deg_t_settled = _settled_cal_or_pooled(r_t, "deg_settled", "deg_cal", "oracle_degradation_ratio")
        rmse_t_cal = _cal_or_pooled(r_t, "rmse_cal_bar", "rmse_bar")
        rmse_t_settled = _settled_cal_or_pooled(r_t, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar")
        rmse_f_cal = _cal_or_pooled(r_f, "rmse_cal_bar", "rmse_bar")
        rmse_f_settled = _settled_cal_or_pooled(r_f, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar")
        rmse_c_cal = _cal_or_pooled(r_c, "rmse_cal_bar", "rmse_bar")
        rmse_c_settled = _settled_cal_or_pooled(r_c, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar")

        checks = {
            "d2_sensitivity_ge_0_75": d2_sens_pass,
            "test_cal_80_deg_cal_le_1_30": _safe_float(deg_t_cal) <= 1.30,
            "test_cal_80_deg_settled_le_1_30": _safe_float(deg_t_settled) <= 1.30,
            "test_cal_80_rmse_cal_le_0_16": _safe_float(rmse_t_cal) <= 0.16,
            "test_cal_80_rmse_settled_le_0_16": _safe_float(rmse_t_settled) <= 0.16,
            "test_cal_80_alpha_mae_le_0_05": _safe_float(r_t.get("alpha_mae")) <= 0.05,
            "test_cal_80_drift_mae_le_0_35": _safe_float(r_t.get("drift_mae")) <= 0.35,
            "ood_func_rmse_cal_le_0_28": _safe_float(rmse_f_cal) <= 0.28,
            "ood_func_rmse_settled_le_0_28": _safe_float(rmse_f_settled) <= 0.28,
            "ood_func_kc_mae_le_0_05": _safe_float(r_f.get("kc_mae")) <= 0.05,
            "ood_corner_rmse_cal_le_0_72": _safe_float(rmse_c_cal) <= 0.72,
            "ood_corner_rmse_settled_le_0_72": _safe_float(rmse_c_settled) <= 0.72,
            "ood_corner_alpha_mae_le_0_08": _safe_float(r_c.get("alpha_mae")) <= 0.08,
            "warm_p50_ms_le_80": warm_p50_max <= 80.0,
        }
        all_ok = all(checks.values())
        path1_checks_by_method[mid] = {
            "passed": all_ok,
            "warm_p50_ms_max": warm_p50_max if math.isfinite(warm_p50_max) else None,
            "composite_score": _composite_score(mid),
            "checks": checks,
        }
        if all_ok:
            path1_passers.append(mid)

    if path1_passers:
        winning_id = min(path1_passers, key=_composite_score)
    elif candidates:
        winning_id = min(candidates, key=_composite_score)
    else:
        winning_id = "M0"

    winning_name = ""
    if winning_id in by_method and by_method[winning_id]:
        winning_name = str(next(iter(by_method[winning_id].values())).get("method_name", ""))

    # Evaluate PATH 3 trigger: severe FiLM attenuation (< 0.60) OR t=0 drift mismatch
    path3_triggered = bool((eta_alpha < 0.60) or (eta_drift < 0.60) or (not t0_consistent))

    # Evaluate PATH 2 trigger: D-1 J_mhe <= J_true AND D-3 r > 0.50 with over-broad L_grad
    j_mhe_med = _safe_float(d1.get("J_mhe_median"), float("inf"))
    j_true_med = _safe_float(d1.get("J_true_median"), 0.0)
    j_ratio_med = _safe_float(d1.get("J_mhe_over_J_true_median"), float("inf"))
    d1_min_shift = bool((j_mhe_med <= j_true_med) or (j_ratio_med <= 1.05))
    d3_r_max = _safe_float(d3.get("max_corr_kc_x_afut"), 0.0)
    l_grad_overbroad = bool((d3.get("l_grad_audit") or {}).get("masks_all_168_future_steps", False))
    path2_triggered = bool(d1_min_shift and l_grad_overbroad and (d3_r_max > 0.50))

    # Evaluate PATH 4 trigger: best method within <= 1.25x of 48h CRLB & multi-day beats single-window
    win_test = (by_method.get(winning_id) or {}).get("test_cal_80") or {}
    crlb_ratios = [
        _safe_float(win_test.get("alpha_crlb_ratio"), float("inf")),
        _safe_float(win_test.get("drift_crlb_ratio"), float("inf")),
    ]
    finite_crlb = [r for r in crlb_ratios if math.isfinite(r)]
    within_crlb_ceiling = bool(finite_crlb and (min(finite_crlb) <= 1.25))

    m2_test_d = _safe_float(((by_method.get("M2") or {}).get("test_cal_80") or {}).get("drift_mae"))
    multiday_best_d = min(
        [
            _safe_float(((by_method.get(m) or {}).get("test_cal_80") or {}).get("drift_mae"))
            for m in ("M3", "M4", "M6", "M6_huber", "M6_iukf")
            if m in by_method
        ],
        default=float("inf"),
    )
    multiday_improves = bool(
        math.isfinite(m2_test_d) and math.isfinite(multiday_best_d) and (multiday_best_d < m2_test_d)
    )
    path4_triggered = bool(within_crlb_ceiling and multiday_improves)

    # Explicit Go-To-Wave-2 Gate (SPEC-PIPETWIN-V2.3-FINAL §3)
    kc_calm_leakage = d2.get("kc_calm_step_to_dyn_leakage")
    if kc_calm_leakage is None:
        kc_calm_leakage = d2.get("kc_truly_steady_to_dyn_leakage")
    if kc_calm_leakage is None:
        kc_calm_leakage = d2.get("kc_steady_to_dyn_leakage")
    d3_test = (d3.get("splits") or {}).get("test") or {}
    d3_test_steady = ((d3_test.get("rmse_by_class_bar") or {}).get("steady_state"))
    d5_faults = d5.get("faults") or {}
    m6_iukf_test = (by_method.get("M6_iukf") or {}).get("test_cal_80") or {}
    m6_iukf_rmse_settled = _settled_cal_or_pooled(
        m6_iukf_test, "rmse_settled_bar", "rmse_cal_bar", "rmse_bar"
    )

    go_to_wave2_checks = {
        "d2_eta_drift_in_0_90_1_10": bool(0.90 <= eta_drift <= 1.10),
        "d2_eta_alpha_ge_0_85": bool(eta_alpha >= 0.85),
        "d2_kc_calm_leakage_lt_0_05": bool(_safe_float(kc_calm_leakage) < 0.05),
        "d3_test_overall_rmse_le_0_045": bool(
            _safe_float(d3_test.get("overall_rmse_bar")) <= 0.045
        ),
        "d3_test_steady_rmse_le_0_045": bool(_safe_float(d3_test_steady) <= 0.045),
        "d5_far_30d_le_0_45": bool(_safe_float(d5.get("far_per_30_days")) <= 0.45),
        "d5_step_meter_bias_tpr_ge_0_96": bool(
            _safe_float((d5_faults.get("step_meter_bias") or {}).get("tpr"), 0.0) >= 0.96
        ),
        "d5_stuck_pressure_tpr_ge_0_96": bool(
            _safe_float((d5_faults.get("stuck_pressure") or {}).get("tpr"), 0.0) >= 0.96
        ),
        "d5_stuck_temperature_tpr_ge_0_96": bool(
            _safe_float((d5_faults.get("stuck_temperature") or {}).get("tpr"), 0.0) >= 0.96
        ),
        "m6_iukf_test_cal_80_rmse_settled_le_0_055": bool(
            _safe_float(m6_iukf_rmse_settled) <= 0.055
        ),
        "m6_iukf_test_cal_80_alpha_mae_le_0_045": bool(
            _safe_float(m6_iukf_test.get("alpha_mae")) <= 0.045
        ),
        "m6_iukf_test_cal_80_drift_mae_le_0_20": bool(
            _safe_float(m6_iukf_test.get("drift_mae")) <= 0.20
        ),
        "m6_iukf_test_cal_80_warm_p50_le_15_ms": bool(
            _safe_float(m6_iukf_test.get("warm_p50_ms")) <= 15.0
        ),
    }
    go_to_wave2_gate = {
        "spec_section": "SPEC-PIPETWIN-V2.3-FINAL §3",
        "passed": bool(all(go_to_wave2_checks.values())),
        "checks": go_to_wave2_checks,
        "values": {
            "eta_drift": eta_drift if math.isfinite(eta_drift) else None,
            "eta_drift_168h": d2.get("eta_drift_168h"),
            "eta_alpha": eta_alpha if math.isfinite(eta_alpha) else None,
            "kc_calm_leakage": (
                float(kc_calm_leakage)
                if kc_calm_leakage is not None and math.isfinite(float(kc_calm_leakage))
                else None
            ),
            "d3_test_overall_rmse_bar": d3_test.get("overall_rmse_bar"),
            "d3_test_steady_rmse_bar": d3_test_steady,
            "d5_far_30d": d5.get("far_per_30_days"),
            "d5_step_meter_bias_tpr": (d5_faults.get("step_meter_bias") or {}).get("tpr"),
            "d5_stuck_pressure_tpr": (d5_faults.get("stuck_pressure") or {}).get("tpr"),
            "d5_stuck_temperature_tpr": (d5_faults.get("stuck_temperature") or {}).get("tpr"),
            "m6_iukf_rmse_settled_bar": m6_iukf_rmse_settled,
            "m6_iukf_alpha_mae": m6_iukf_test.get("alpha_mae"),
            "m6_iukf_drift_mae": m6_iukf_test.get("drift_mae"),
            "m6_iukf_warm_p50_ms": m6_iukf_test.get("warm_p50_ms"),
        },
    }

    # Mutually exclusive path resolution (Section 6)
    if path1_passers:
        recommended_path = "PATH_1"
        path_title = "Calibration Upgrade Wins (Proceed Directly to Wave 2)"
        mandatory_action = (
            f"Zero retraining needed for PI-GRU. Promote {winning_id} ({winning_name}) into "
            "pipetwin_train/mhe_eval.py (v2.4.0), and launch Wave 2 (PI-LSTM, FNO-FiLM, Transformer) "
            "under the unified v2.3 mass-skip & M6_iukf contract."
        )
    elif path3_triggered:
        recommended_path = "PATH_3"
        path_title = "X_hist Shortcutting Remediation"
        mandatory_action = (
            "Severe FiLM sensitivity attenuation (eta < 0.60) or t=0 drift mismatch detected in D-2. "
            "Verify/fix t=0 drift consistency in X_hist first (zero-retrain check); if eta_p stays < 0.60, "
            "introduce parameter-consistent X_hist regularization / masked-dP history training before Wave 2 "
            "so FiLM carries full physical authority."
        )
    elif path2_triggered:
        recommended_path = "PATH_2"
        path_title = "Surrogate L_grad / Steady-Tail Patch Before Wave 2"
        mandatory_action = (
            f"Fix physics.py so L_grad masks strictly truly steady future timesteps (r={d3_r_max:.3f} > 0.50 "
            f"between steady_state tail RMSE and |k_c - 1.0| * A_fut), adopt {winning_id} ({winning_name}) "
            "in mhe_eval.py, retrain PI-GRU and launch Wave 2 under unified v2.3 physics."
        )
    else:
        recommended_path = "PATH_4"
        path_title = (
            "Physical Observability Ceiling Confirmed (D-4 CRLB)"
            if path4_triggered
            else "Physical Observability & Partial-Gate Review (Fallback PATH_4)"
        )
        mandatory_action = (
            f"Keep surrogate training frozen, adopt multi-day recursive estimator ({winning_id}: {winning_name}), "
            "report the D-4 theoretical CRLB curve alongside MHE results in the manuscript, and optionally "
            "compile a 15-min (900 s, 0 PDE re-runs) Phase-2 projection to sharpen transient k_c identifiability."
        )

    return {
        "spec_id": "SPEC-CAL-BENCH-V1.0",
        "remediation_spec_id": "SPEC-PIPETWIN-V2.3-FINAL",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recommended_path": recommended_path,
        "path_title": path_title,
        "mandatory_engineering_action": mandatory_action,
        "winning_method_id": winning_id,
        "winning_method_name": winning_name,
        "go_to_wave2_gate": go_to_wave2_gate,
        "gate_evaluations": {
            "PATH_1_passers": path1_passers,
            "PATH_1_by_method": path1_checks_by_method,
            "PATH_2_triggered": path2_triggered,
            "PATH_2_details": {
                "d1_minimum_shift": d1_min_shift,
                "l_grad_masks_all_168": l_grad_overbroad,
                "d3_max_corr_kc_x_afut": d3_r_max,
            },
            "PATH_3_triggered": path3_triggered,
            "PATH_3_details": {
                "eta_alpha": eta_alpha,
                "eta_drift": eta_drift,
                "t0_drift_consistent": t0_consistent,
            },
            "PATH_4_triggered": path4_triggered,
            "PATH_4_details": {
                "within_1_25x_crlb_48h": within_crlb_ceiling,
                "multiday_beats_static_m2": multiday_improves,
                "m2_test_drift_mae": m2_test_d if math.isfinite(m2_test_d) else None,
                "multiday_best_test_drift_mae": (
                    multiday_best_d if math.isfinite(multiday_best_d) else None
                ),
            },
        },
        "d4_crlb_reference": (d4.get("suites") or {}),
    }


# ---------------------------------------------------------------------------
# End-to-End Zero-Retraining Benchmark Orchestrator
# ---------------------------------------------------------------------------


def run_calibration_benchmark(
    *,
    projection_dir: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    pvt_path: Optional[Union[str, Path]] = None,
    projection_tag: str = "proj_1h_lh13_lf168_modal_scada",
    input_root: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    predictions_eval_path: Optional[Union[str, Path]] = None,
    eval_scorecard_path: Optional[Union[str, Path]] = None,
    runs_dir: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "runs/calibration_bench",
    methods: Sequence[str] = DEFAULT_METHOD_IDS,
    smoke: bool = False,
    max_scenarios_per_suite: Optional[int] = None,
    reuse_m0_ood: bool = True,
    export_predictions_parquet: bool = True,
    allow_cpu_fallback: bool = True,
    model_override: Optional[torch.nn.Module] = None,
    base_model_name: str = "pi_gru",
    m0_max_iter: int = 20,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute complete Phase A (D-1..D-5), Phase B (M0..M7), and Phase C Decision Gate."""
    t_all_0 = time.perf_counter()

    # 1. Discover projection assets & run strict startup invariance checks
    assets = discover_projection_assets(
        data_root=data_dir,
        projection_dir=projection_dir,
        pvt_path=pvt_path,
        projection_tag=projection_tag,
        input_root=input_root,
        require_all_splits=False,
    )
    device, _amp_dtype, _use_scaler = detect_device_and_amp(
        allow_cpu_fallback=bool(allow_cpu_fallback), prefer_fp16=False
    )
    normalizer = PipelineNormalizer.from_json(
        assets["normalization_path"],
        expected_sha256=assets.get("expected_norm_sha256"),
        verbose=verbose,
    )
    dsti = DSTIReconstructor(assets["modal_basis_path"], verbose=verbose).to(device)
    pvt_table = TorchPVTTable(assets["pvt_path"]).to(device)

    pvt_parity = verify_pvt_parity(
        assets["projection_dir"],
        pvt_table,
        modal_basis_path=assets["modal_basis_path"],
        device=device,
        tol=1.0e-4,
        max_checked=64,
        split="train",
        verbose=verbose,
    )

    # 2. Discover & load frozen Stage-B surrogate checkpoint (zero retraining)
    stage_b_artifacts = discover_frozen_stage_b_artifacts(
        checkpoint_path=checkpoint_path,
        predictions_eval_path=predictions_eval_path,
        eval_scorecard_path=eval_scorecard_path,
        runs_dir=runs_dir,
        input_root=input_root,
    )

    if model_override is not None:
        model = unwrap_model(model_override).to(device=device, dtype=torch.float32)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model_meta: Dict[str, Any] = {
            "arch": getattr(model, "arch_name", base_model_name),
            "source": "model_override",
        }
    else:
        ckpt_resolved = stage_b_artifacts["checkpoint_path"]
        if ckpt_resolved is None:
            raise FileNotFoundError(
                "Could not locate frozen Stage-B checkpoint_best.pt. "
                "Pass --checkpoint / --runs-dir or mount pipetwin-v4-1-train-pi-gru."
            )
        model, model_meta = load_frozen_surrogate(
            ckpt_resolved,
            normalizer,
            dsti,
            pvt_table,
            device,
        )

    eff_base_name = str(model_meta.get("arch") or base_model_name)

    try:
        from ..telemetry import StructuredRunLogger
    except ImportError:
        StructuredRunLogger = None  # type: ignore[assignment]

    struct_logger = (
        StructuredRunLogger(output_dir, kernel="bench_calibration", arch=eff_base_name)
        if StructuredRunLogger is not None
        else None
    )
    if struct_logger is not None:
        struct_logger.write_run_manifest(
            hparams=model_meta.get("hparams") or {},
            dataset_sha256={"normalization_sha256": assets.get("expected_norm_sha256")},
            extra={
                "projection_tag": str(projection_tag),
                "smoke": bool(smoke),
                "methods": [normalize_method_id(m) for m in methods],
            },
        )

    # 3. Load the three mandatory benchmark suites
    eff_max_scen = (
        int(max_scenarios_per_suite)
        if max_scenarios_per_suite is not None
        else (10 if smoke else None)
    )
    suites, suite_meta = load_benchmark_suites(
        assets["projection_dir"],
        n_test_cal=80,
        max_scenarios_per_suite=eff_max_scen,
        seed=20261205,
    )
    if verbose:
        print(
            f"[SUITES] Loaded benchmark suites on {device}: {suite_meta['counts']} "
            f"(smoke={smoke}, base_model={eff_base_name})",
            flush=True,
        )

    # 4. Compute Oracle & Gate C.4 Weymouth baselines across all 3 suites
    weymouth_map = load_weymouth_rmse_by_split(assets["projection_dir"])
    oracle_by_suite = evaluate_oracle_suites(
        model,
        normalizer,
        device,
        suites,
        predictions_eval_path=stage_b_artifacts["predictions_eval_path"],
        base_model_name=eff_base_name,
    )

    # 5. Phase A: Forensic Diagnostics (D-1 through D-5)
    # Load compact clean validation scenarios for Fix 4b AR(1)-prewhitened CUSUM calibration
    val_scenarios_cal: Dict[str, List[Dict[str, Any]]] = {}
    val_raw = load_split_scenarios(assets["projection_dir"], "val")
    if val_raw:
        n_val_cap = min(10 if smoke else 40, len(val_raw))
        val_keep = list(val_raw.keys())[:n_val_cap]
        val_scenarios_cal = {sid: val_raw[sid] for sid in val_keep}

    d1_per_suite = min(10, eff_max_scen) if eff_max_scen is not None else 10
    d2_n_win = 16 if smoke else 64
    phase_a_t0 = time.perf_counter()
    phase_a = run_phase_a_diagnostics(
        model,
        normalizer,
        pvt_table,
        device,
        assets["projection_dir"],
        suites,
        val_scenarios=val_scenarios_cal if val_scenarios_cal else None,
        predictions_eval_path=stage_b_artifacts["predictions_eval_path"],
        base_model_name=eff_base_name,
        d1_scenarios_per_suite=d1_per_suite,
        d2_n_windows=d2_n_win,
        window_hours=48,
        m0_max_iter=int(m0_max_iter),
        verbose=verbose,
    )
    phase_a["pvt_parity"] = pvt_parity
    phase_a["suite_metadata"] = suite_meta
    phase_a["model_metadata"] = model_meta
    if struct_logger is not None:
        struct_logger.log_event(
            "phase_a_diagnostics",
            metrics={
                "eta_alpha": (phase_a.get("D2_film_sensitivity") or {}).get("eta_alpha"),
                "eta_drift": (phase_a.get("D2_film_sensitivity") or {}).get("eta_drift"),
                "eta_drift_168h": (phase_a.get("D2_film_sensitivity") or {}).get("eta_drift_168h"),
                "d5_far_30d": (phase_a.get("D5_cusum_audit") or {}).get("far_per_30_days"),
            },
            wall_s=float(time.perf_counter() - phase_a_t0),
        )

    # 6. Phase B: Online Calibration Methodology Arena (M0..M7 + M6_huber + M6_iukf)
    norm_methods = tuple(normalize_method_id(m) for m in methods)
    if verbose:
        print("=" * 84, flush=True)
        print(f" PHASE B — ONLINE CALIBRATION ARENA ({', '.join(norm_methods)})", flush=True)
        print("=" * 84, flush=True)

    leaderboard_rows: List[Dict[str, Any]] = []
    all_pred_records: List[Dict[str, Any]] = []
    test_thetas_by_method: Dict[str, Dict[str, np.ndarray]] = {}
    origin_settling_by_method: Dict[str, Dict[str, Any]] = {}
    d4_suites = (phase_a.get("D4_crlb_observability") or {}).get("suites") or {}

    for mid in norm_methods:
        extra_kwargs: Dict[str, Any] = {}
        if mid == "M0":
            extra_kwargs["max_iter"] = int(m0_max_iter)
        calibrator = build_calibrator(
            mid,
            model,
            normalizer,
            device,
            pvt_table=pvt_table,
            **extra_kwargs,
        )

        for suite_name in BENCHMARK_SUITES:
            scen_map = suites.get(suite_name) or {}
            if not scen_map:
                continue
            crlb_48 = (
                (((d4_suites.get(suite_name) or {}).get("horizons") or {}).get("48h") or {}).get(
                    "crlb_median"
                )
                or {}
            )
            oracle_m = oracle_by_suite.get(suite_name) or {}
            weym_r = weymouth_map.get(suite_name)

            # Reuse cached M0 OOD outputs only on full runs when explicitly enabled
            t_suite_call = time.perf_counter()
            reused = None
            if mid == "M0" and reuse_m0_ood and (not smoke) and eff_max_scen is None:
                reused = _try_load_cached_m0_suite(
                    suite_name,
                    scen_map,
                    stage_b_artifacts["predictions_eval_path"],
                    stage_b_artifacts["eval_scorecard_path"],
                    eff_base_name,
                    oracle_m,
                    weym_r,
                    crlb_48,
                )

            if reused is not None:
                row, recs, final_th = reused
                if verbose:
                    print(
                        f"[M0 lbfgs_baseline        ] {suite_name:<28} | "
                        f"RMSE={row['rmse_bar']:.4f} bar (CACHED Stage-B reuse)",
                        flush=True,
                    )
            else:
                row, recs, final_th = evaluate_calibrator_on_suite(
                    calibrator,
                    model,
                    normalizer,
                    device,
                    suite_name,
                    scen_map,
                    oracle_metrics=oracle_m,
                    weymouth_rmse=weym_r,
                    crlb_48h=crlb_48,
                    base_model_name=eff_base_name,
                    collect_predictions=bool(export_predictions_parquet),
                    verbose=verbose,
                )

            orig_sum = row.pop("_origin_settling_summary", None)
            if orig_sum is not None:
                origin_settling_by_method.setdefault(mid, {})[suite_name] = orig_sum
            leaderboard_rows.append(row)
            if struct_logger is not None:
                struct_logger.log_event(
                    "phase_b_calibrator",
                    metrics={
                        "method_id": mid,
                        "split": suite_name,
                        "rmse_settled_bar": row.get("rmse_settled_bar"),
                        "rmse_cal_bar": row.get("rmse_cal_bar"),
                        "alpha_mae": row.get("alpha_mae"),
                        "kc_mae": row.get("kc_mae"),
                        "drift_mae": row.get("drift_mae"),
                        "warm_p50_ms": row.get("warm_p50_ms"),
                    },
                    origin=f"{mid}:{suite_name}",
                    wall_s=float(time.perf_counter() - t_suite_call),
                )
            if export_predictions_parquet:
                all_pred_records.extend(recs)
            if suite_name == "test_cal_80":
                test_thetas_by_method[mid] = final_th

    # Explicit M4 W={48, 72, 96}h window-length ablation
    m4_ablation = _run_m4_window_ablation(
        model,
        normalizer,
        pvt_table,
        device,
        suites,
        horizons_h=(48, 72, 96),
        max_scenarios=min(5 if smoke else 20, max((len(v) for v in suites.values()), default=0)),
    )

    # 7. Phase C: Evaluate Quantitative Decision Gate & Winning-Calibrator D-5 CUSUM Audit
    decision_report = evaluate_decision_gate(phase_a, leaderboard_rows)
    win_id = str(decision_report["winning_method_id"])
    win_thetas = test_thetas_by_method.get(win_id)
    winning_cusum = run_d5_cusum_audit(
        model,
        normalizer,
        device,
        suites.get("test_cal_80") or {},
        val_scenarios=val_scenarios_cal if val_scenarios_cal else None,
        theta_by_scenario=win_thetas,
        window_hours=48,
    )
    decision_report["winning_calibrator_d5_cusum"] = winning_cusum
    win_origin_map = dict(origin_settling_by_method.get(win_id) or {})
    win_origin_map["by_method"] = origin_settling_by_method
    decision_report["origin_settling_summary"] = win_origin_map
    decision_report["m4_window_horizon_ablation"] = m4_ablation
    decision_report["device"] = str(device)
    decision_report["smoke_mode"] = bool(smoke)
    decision_report["total_wall_s"] = float(time.perf_counter() - t_all_0)
    decision_report["oracle_rmse_by_suite"] = {
        sp: ((m.get("overall") or {}).get("rmse_bar")) for sp, m in oracle_by_suite.items()
    }
    decision_report["oracle_cal_rmse_by_suite"] = {
        sp: ((m.get("calibrated") or m.get("overall") or {}).get("rmse_bar"))
        for sp, m in oracle_by_suite.items()
    }
    decision_report["oracle_settled_rmse_by_suite"] = {
        sp: ((m.get("settled") or m.get("calibrated") or m.get("overall") or {}).get("rmse_bar"))
        for sp, m in oracle_by_suite.items()
    }

    # Populate D-5 CUSUM fields on winning method's test_cal_80 row (and M0 baseline row)
    win_faults = winning_cusum.get("faults") or {}
    delay_vals = [
        float(fv["detection_delay_median_h"])
        for fv in win_faults.values()
        if fv.get("detection_delay_median_h") is not None
    ]
    win_delay_med = float(np.median(delay_vals)) if delay_vals else None
    d5_base = phase_a.get("D5_cusum_audit") or {}
    d5_base_faults = d5_base.get("faults") or {}
    d5_base_delays = [
        float(fv["detection_delay_median_h"])
        for fv in d5_base_faults.values()
        if fv.get("detection_delay_median_h") is not None
    ]

    for row in leaderboard_rows:
        if row["split"] != "test_cal_80":
            continue
        if row["method_id"] == win_id:
            row["cusum_far_30d"] = winning_cusum.get("far_per_30_days")
            row["cusum_step_bias_tpr"] = (win_faults.get("step_meter_bias") or {}).get("tpr")
            row["cusum_stuck_p_tpr"] = (win_faults.get("stuck_pressure") or {}).get("tpr")
            row["cusum_stuck_t_tpr"] = (win_faults.get("stuck_temperature") or {}).get("tpr")
            row["cusum_delay_median_h"] = win_delay_med
        elif row["method_id"] == "M0":
            row["cusum_far_30d"] = d5_base.get("far_per_30_days")
            row["cusum_step_bias_tpr"] = (d5_base_faults.get("step_meter_bias") or {}).get("tpr")
            row["cusum_stuck_p_tpr"] = (d5_base_faults.get("stuck_pressure") or {}).get("tpr")
            row["cusum_stuck_t_tpr"] = (d5_base_faults.get("stuck_temperature") or {}).get("tpr")
            row["cusum_delay_median_h"] = (
                float(np.median(d5_base_delays)) if d5_base_delays else None
            )

    if verbose:
        print(format_leaderboard_table(leaderboard_rows), flush=True)
        print("=" * 84, flush=True)
        print(
            f" PHASE C DECISION GATE: {decision_report['recommended_path']} — "
            f"{decision_report['path_title']}",
            flush=True,
        )
        print(
            f" Winning Calibrator : {win_id} ({decision_report['winning_method_name']})",
            flush=True,
        )
        print(f" Mandatory Action   : {decision_report['mandatory_engineering_action']}", flush=True)
        print(f" Total Wall Time    : {decision_report['total_wall_s']:.1f} s", flush=True)
        print("=" * 84, flush=True)

    # 8. Export all four artifacts atomically + structured logs & SHA-256 manifest
    exported_paths = export_benchmark_artifacts(
        output_dir,
        phase_a_diagnostics=phase_a,
        leaderboard_rows=leaderboard_rows,
        decision_report=decision_report,
        prediction_records=all_pred_records if export_predictions_parquet else None,
    )
    if struct_logger is not None:
        struct_logger.log_event(
            "phase_c_decision_gate",
            metrics={
                "recommended_path": decision_report.get("recommended_path"),
                "winning_method_id": win_id,
                "go_to_wave2_passed": (decision_report.get("go_to_wave2_gate") or {}).get("passed"),
            },
            wall_s=float(decision_report["total_wall_s"]),
        )
        sha_path = struct_logger.write_sha256_manifest()
        exported_paths["structured_logs_dir"] = str(struct_logger.logs_dir)
        exported_paths["sha256_manifest_txt"] = str(sha_path)

    return {
        "phase_a": phase_a,
        "leaderboard_rows": leaderboard_rows,
        "decision_report": decision_report,
        "exported_paths": exported_paths,
        "oracle_by_suite": oracle_by_suite,
    }


__all__ = [
    "discover_frozen_stage_b_artifacts",
    "evaluate_calibrator_on_suite",
    "evaluate_decision_gate",
    "evaluate_oracle_suites",
    "load_frozen_surrogate",
    "load_weymouth_rmse_by_split",
    "run_calibration_benchmark",
]

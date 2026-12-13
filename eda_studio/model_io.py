"""Read-only model evaluation, training history, calibration & whip analytics I/O.

Pure Python / PyArrow / NumPy / Pandas module with zero Streamlit dependency.
Discovers Wave 1-3 benchmark bundles under ``<projections_dir>/eval_runs/``,
loads paired SCADA/clean projection truth slices lazily, and computes near-t0
whip diagnostics and event-window rankings.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Constants & Canonical Mappings
# ---------------------------------------------------------------------------

_ARCH_LABELS: Dict[str, str] = {
    "pi_gru": "PI-GRU",
    "pi_lstm": "PI-LSTM",
    "fno_film": "FNO-FiLM",
    "transformer": "Transformer",
}

_OOD_SPLIT_TO_EVENT_FAMILY: Dict[str, str] = {
    "ood_v4_0_amplitude": "ood_amplitude",
    "ood_v4_0_corner_mhe": "ood_corner_mhe",
    "ood_v4_0_functional_zeroshot": "ood_functional",
}

_POOL_META_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "event_family",
    "split",
    "alpha_eps",
    "k_c",
    "lhs_eps_drift_prior_kg_s",
    "p_anchor_bar",
    "m_ss_kg_s",
)

_HISTORY_DF_COLUMNS: Tuple[str, ...] = (
    "epoch",
    "lr",
    "j_hpo",
    "best_j_hpo",
    "ep_wall_s",
    "cum_wall_min",
    "val_overall_rmse_bar",
    "val_steady_rmse_bar",
    "val_mild_rmse_bar",
    "val_heavy_rmse_bar",
    "val_linepack_rmse_t",
    "train_total",
    "L_data",
    "L_modal",
    "L_eos",
    "L_mass",
    "L_grad",
    "grad_norm_mean",
)

_BY_EVENT_COLUMNS: Tuple[str, ...] = (
    "model_name",
    "event_family",
    "n_windows",
    "h1_in",
    "h1_out",
    "h6_in",
    "h6_out",
    "h24_in",
    "h24_out",
    "full_in",
    "full_out",
    "h1_in_dep0",
    "h1_out_dep0",
)

_WINDOW_RANKING_COLUMNS: Tuple[str, ...] = (
    "scenario_id",
    "t0_s",
    "t0_h",
    "event_family",
    "window_class",
    "a_tau",
    "sharpness_score",
    "swing48_bar",
    "dp0_in_bar",
    "dp0_out_bar",
    "mean_rmse_bar",
    "max_h1_abs_err_bar",
)


def _release_native_memory() -> None:
    """Release unused Arrow memory buffers and trim glibc arenas."""
    pa.default_memory_pool().release_unused()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _arch_label(arch: str) -> str:
    key = str(arch or "").strip().lower()
    if key in _ARCH_LABELS:
        return _ARCH_LABELS[key]
    return str(arch).replace("_", "-").upper() if arch else "Unknown"


def _infer_arch_from_run_id(run_id: str) -> str:
    low = run_id.lower().replace("-", "_")
    for arch_key in ("pi_gru", "pi_lstm", "fno_film", "transformer"):
        if arch_key in low:
            return arch_key
    return "unknown"


def _decode_kv_metadata(raw_meta: Optional[Mapping[bytes, bytes]]) -> Dict[str, str]:
    if not raw_meta:
        return {}
    out: Dict[str, str] = {}
    for k, v in raw_meta.items():
        ks = k.decode("utf-8", errors="replace") if isinstance(k, bytes) else str(k)
        vs = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
        out[ks] = vs
    return out


def _read_json_safe(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _to_python_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if np.isnan(f) else f
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinalBenchmarkBundle:
    """Discovered Wave-3 multi-architecture benchmark artifact bundle."""

    bundle_id: str
    root_dir: Path
    scorecard_path: Optional[Path]
    leaderboard_path: Optional[Path]
    predictions_path: Optional[Path]
    figures_dir: Optional[Path]
    event_diag_dir: Optional[Path]
    latex_dir: Optional[Path]


@dataclass(frozen=True)
class TrainingRunBundle:
    """Discovered Stage-B training run containing ``metrics_history.json``."""

    run_id: str
    arch: str
    arch_label: str
    run_dir: Path
    history_path: Path
    eval_scorecard_path: Optional[Path]
    trials_path: Optional[Path]
    predictions_path: Optional[Path]


@dataclass(frozen=True)
class CalibrationBenchBundle:
    """Discovered calibration arena benchmark directory."""

    bundle_id: str
    root_dir: Path
    leaderboard_path: Path
    decision_report_path: Optional[Path]
    phase_a_path: Optional[Path]
    predictions_path: Optional[Path]


@dataclass(frozen=True)
class BenchmarkInventory:
    """Complete inventory of discovered benchmark, training, and calibration runs."""

    eval_runs_root: Path
    final_bundles: List[FinalBenchmarkBundle]
    training_runs: List[TrainingRunBundle]
    calibration_bundles: List[CalibrationBenchBundle]


# ---------------------------------------------------------------------------
# Discovery & Paired Data Helpers
# ---------------------------------------------------------------------------


def _scan_dirs_bounded(root: Path, max_depth: int = 4) -> List[Path]:
    dirs: List[Path] = []
    if not root.is_dir():
        return dirs
    for cur_str, subdirs, _ in os.walk(root):
        cur = Path(cur_str)
        rel_parts = cur.relative_to(root).parts
        depth = len(rel_parts)
        dirs.append(cur)
        if depth >= max_depth:
            subdirs[:] = []
        else:
            subdirs[:] = sorted(d for d in subdirs if not d.startswith("."))
    return dirs


def _find_first_file(candidates: Sequence[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _calibration_sort_key(bundle_id: str) -> Tuple[int, str]:
    low = bundle_id.lower()
    if "v2-3-r2" in low or "v2_3_r2" in low:
        rank = 0
    elif "v2-3" in low or "v2_3" in low:
        rank = 1
    elif "v2_2" in low or "v2-2" in low:
        rank = 2
    elif "smoke" in low:
        rank = 3
    else:
        rank = 4
    return (rank, bundle_id)


def _training_sort_key(bundle: TrainingRunBundle) -> Tuple[int, str, str]:
    low = bundle.run_id.lower()
    if "v2-3" in low or "v2_3" in low:
        rank = 0
    elif "v2-2" in low or "v2_2" in low:
        rank = 1
    else:
        rank = 2
    return (rank, bundle.arch, bundle.run_id)


def discover_benchmark_bundles(projections_dir: Union[str, Path]) -> BenchmarkInventory:
    """Scan ``<projections_dir>/eval_runs/`` (depth <= 4) for Wave 1-3 artifacts."""
    eval_root = Path(projections_dir) / "eval_runs"
    if not eval_root.is_dir():
        return BenchmarkInventory(
            eval_runs_root=eval_root,
            final_bundles=[],
            training_runs=[],
            calibration_bundles=[],
        )

    final_bundles: List[FinalBenchmarkBundle] = []
    training_by_run_dir: Dict[Path, TrainingRunBundle] = {}
    calibration_bundles: List[CalibrationBenchBundle] = []

    for d in _scan_dirs_bounded(eval_root, max_depth=4):
        rel = d.relative_to(eval_root)
        rel_id = rel.as_posix() if rel.parts else d.name

        # 1. Final multi-arch benchmark bundle
        sc_p = d / "master_scorecard.json"
        lb_p = d / "master_leaderboard.csv"
        pr_p = d / "master_predictions.parquet"
        if sc_p.is_file() or lb_p.is_file() or pr_p.is_file():
            fig_d = d / "figures_300dpi"
            ev_d = d / "event_timeseries_diagnostics"
            tex_d = d / "latex_tables"
            final_bundles.append(
                FinalBenchmarkBundle(
                    bundle_id=rel_id,
                    root_dir=d.resolve(),
                    scorecard_path=sc_p.resolve() if sc_p.is_file() else None,
                    leaderboard_path=lb_p.resolve() if lb_p.is_file() else None,
                    predictions_path=pr_p.resolve() if pr_p.is_file() else None,
                    figures_dir=fig_d.resolve() if fig_d.is_dir() else None,
                    event_diag_dir=ev_d.resolve() if ev_d.is_dir() else None,
                    latex_dir=tex_d.resolve() if tex_d.is_dir() else None,
                )
            )

        # 2. Stage-B training run (direct metrics_history.json or runs/metrics_history.json)
        mh_p = d / "metrics_history.json"
        if mh_p.is_file():
            if d.name == "runs" and d != eval_root and d.parent != eval_root:
                run_dir = d.parent
            else:
                run_dir = d
            run_dir_res = run_dir.resolve()
            run_rel = run_dir.relative_to(eval_root)
            run_id = run_rel.as_posix() if run_rel.parts else run_dir.name
            meta_doc = _read_json_safe(mh_p) or {}
            arch = str(meta_doc.get("arch") or "").strip() or _infer_arch_from_run_id(run_id)
            candidate_dirs = [d, run_dir, run_dir / "runs"]
            eval_sc = _find_first_file([c / "eval_scorecard.json" for c in candidate_dirs])
            trials_p = _find_first_file([c / "trials_table.csv" for c in candidate_dirs])
            preds_p = _find_first_file([c / "predictions_eval.parquet" for c in candidate_dirs])
            bundle = TrainingRunBundle(
                run_id=run_id,
                arch=arch,
                arch_label=_arch_label(arch),
                run_dir=run_dir_res,
                history_path=mh_p.resolve(),
                eval_scorecard_path=eval_sc,
                trials_path=trials_p,
                predictions_path=preds_p,
            )
            if run_dir_res not in training_by_run_dir or d == run_dir:
                training_by_run_dir[run_dir_res] = bundle

        # 3. Calibration benchmark directory
        cal_lb_p = d / "calibration_leaderboard.csv"
        if cal_lb_p.is_file():
            dec_p = d / "calibration_decision_report.json"
            pha_p = d / "diagnostics_phase_a.json"
            cpr_p = d / "calibration_predictions.parquet"
            calibration_bundles.append(
                CalibrationBenchBundle(
                    bundle_id=rel_id,
                    root_dir=d.resolve(),
                    leaderboard_path=cal_lb_p.resolve(),
                    decision_report_path=dec_p.resolve() if dec_p.is_file() else None,
                    phase_a_path=pha_p.resolve() if pha_p.is_file() else None,
                    predictions_path=cpr_p.resolve() if cpr_p.is_file() else None,
                )
            )

    final_bundles.sort(
        key=lambda b: (0 if "final_benchmark" in b.bundle_id.lower() else 1, b.bundle_id)
    )
    training_runs = sorted(training_by_run_dir.values(), key=_training_sort_key)
    calibration_bundles.sort(key=lambda b: _calibration_sort_key(b.bundle_id))

    return BenchmarkInventory(
        eval_runs_root=eval_root.resolve(),
        final_bundles=final_bundles,
        training_runs=training_runs,
        calibration_bundles=calibration_bundles,
    )


def find_paired_projections(projections_dir: Union[str, Path]) -> Dict[str, Optional[Path]]:
    """Locate paired ``modal_scada`` and ``modal_clean`` projection directories."""
    proj_root = Path(projections_dir)
    if not proj_root.is_dir():
        return {"scada": None, "clean": None}

    shard_dirs = [
        p for p in sorted(proj_root.iterdir()) if p.is_dir() and (p / "shards").is_dir()
    ]

    def _pick(primary_token: str, fallback_suffix: str) -> Optional[Path]:
        exact = [p for p in shard_dirs if primary_token in p.name.lower()]
        if not exact:
            exact = [
                p
                for p in shard_dirs
                if p.name.lower().endswith(fallback_suffix) or fallback_suffix.lstrip("_") in p.name.lower()
            ]
        if not exact:
            return None
        exact.sort(key=lambda p: (0 if "8k" in p.name.lower() else 1, p.name))
        return exact[0].resolve()

    return {
        "scada": _pick("modal_scada", "_scada"),
        "clean": _pick("modal_clean", "_clean"),
    }


def load_pool_event_family_map(
    physics_pool_dir: Union[str, Path],
    view_id: Optional[str] = None,
    extra_meta_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load per-scenario metadata (``event_family``, ``split``, physics priors) from manifests."""
    pool_dir = Path(physics_pool_dir)
    frames: List[pd.DataFrame] = []

    view_file = (pool_dir / "views" / f"{view_id}.json") if view_id else None
    if view_id and view_file is not None and view_file.is_file():
        from eda_studio.io_layer import load_view_manifests

        bundle = load_view_manifests(pool_dir, str(view_id), use_cache=False)
        all_df = bundle.get("all_manifest_df")
        if isinstance(all_df, pd.DataFrame) and not all_df.empty:
            cols = [c for c in _POOL_META_COLUMNS if c in all_df.columns]
            if "scenario_id" in cols:
                frames.append(all_df[cols].copy())
    elif pool_dir.is_dir():
        manifest_paths: List[Path] = []
        for sub in ("campaigns", "ood_packs"):
            sub_dir = pool_dir / sub
            if sub_dir.is_dir():
                manifest_paths.extend(sorted(sub_dir.glob("*/manifest.parquet")))
        for mpath in manifest_paths:
            try:
                pf = pq.ParquetFile(mpath, memory_map=False)
                avail = set(pf.schema_arrow.names)
                cols = [c for c in _POOL_META_COLUMNS if c in avail]
                if "scenario_id" not in cols:
                    continue
                tbl = pf.read(columns=cols, use_threads=False)
                frames.append(tbl.to_pandas())
                del tbl
            except Exception:
                continue

    if extra_meta_path is not None:
        ep = Path(extra_meta_path)
        if ep.is_file():
            try:
                pf = pq.ParquetFile(ep, memory_map=False)
                avail = set(pf.schema_arrow.names)
                cols = [c for c in _POOL_META_COLUMNS if c in avail]
                if "scenario_id" in cols:
                    tbl = pf.read(columns=cols, use_threads=False)
                    frames.append(tbl.to_pandas())
                    del tbl
            except Exception:
                pass

    if not frames:
        _release_native_memory()
        return {}

    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if df.empty or "scenario_id" not in df.columns:
        _release_native_memory()
        return {}

    other_cols = [c for c in df.columns if c != "scenario_id"]
    sids = df["scenario_id"].astype(str).tolist()
    col_lists = {c: df[c].tolist() for c in other_cols}
    out: Dict[str, Dict[str, Any]] = {}
    for idx, sid in enumerate(sids):
        if sid not in out:
            out[sid] = {c: _to_python_scalar(col_lists[c][idx]) for c in other_cols}

    _release_native_memory()
    return out


# ---------------------------------------------------------------------------
# Artifact Loaders
# ---------------------------------------------------------------------------


def load_master_scorecard(path: Union[str, Path]) -> Dict[str, Any]:
    """Load ``master_scorecard.json`` safely; returns ``{}`` if absent/invalid."""
    doc = _read_json_safe(Path(path))
    return doc if doc is not None else {}


def load_master_leaderboard(path: Union[str, Path]) -> pd.DataFrame:
    """Load ``master_leaderboard.csv`` safely; returns empty DataFrame if absent."""
    p = Path(path)
    if not p.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def load_training_history(path: Union[str, Path]) -> Dict[str, Any]:
    """Load Stage-B ``metrics_history.json`` into normalized summary + ``epochs_df``."""
    p = Path(path)
    doc = _read_json_safe(p)
    if doc is None:
        return {
            "arch": "",
            "best_epoch": 0,
            "best_j_hpo": float("nan"),
            "hparams": {},
            "epochs_df": pd.DataFrame(columns=list(_HISTORY_DF_COLUMNS)),
        }

    raw_best_j = doc.get("best_j_hpo")
    best_j = float(raw_best_j) if raw_best_j is not None else float("nan")
    epochs = doc.get("epochs") or []
    rows: List[Dict[str, Any]] = []
    cum_wall_s = 0.0

    for idx, ep in enumerate(epochs):
        if not isinstance(ep, Mapping):
            continue
        tr = ep.get("train") or {}
        val = ep.get("val") or {}
        val_ov = val.get("overall") or {}
        val_ss = val.get("steady_state") or {}
        val_md = val.get("mild_transient") or {}
        val_hv = val.get("heavy_transient") or {}

        wall_raw = ep.get("ep_wall_s", tr.get("wall_s"))
        ep_wall_s = float(wall_raw) if wall_raw is not None else float("nan")
        if np.isfinite(ep_wall_s):
            cum_wall_s += ep_wall_s

        lp_t = val_ov.get("linepack_rmse_t")
        if lp_t is None and val_ov.get("linepack_rmse_kg") is not None:
            lp_t = float(val_ov["linepack_rmse_kg"]) / 1000.0

        rows.append(
            {
                "epoch": int(ep.get("epoch", idx + 1)),
                "lr": float(ep["lr"]) if ep.get("lr") is not None else float("nan"),
                "j_hpo": float(ep["j_hpo"]) if ep.get("j_hpo") is not None else float("nan"),
                "best_j_hpo": (
                    float(ep["best_j_hpo"]) if ep.get("best_j_hpo") is not None else float("nan")
                ),
                "ep_wall_s": ep_wall_s,
                "cum_wall_min": cum_wall_s / 60.0,
                "val_overall_rmse_bar": (
                    float(val_ov["rmse_bar"]) if val_ov.get("rmse_bar") is not None else float("nan")
                ),
                "val_steady_rmse_bar": (
                    float(val_ss["rmse_bar"]) if val_ss.get("rmse_bar") is not None else float("nan")
                ),
                "val_mild_rmse_bar": (
                    float(val_md["rmse_bar"]) if val_md.get("rmse_bar") is not None else float("nan")
                ),
                "val_heavy_rmse_bar": (
                    float(val_hv["rmse_bar"]) if val_hv.get("rmse_bar") is not None else float("nan")
                ),
                "val_linepack_rmse_t": float(lp_t) if lp_t is not None else float("nan"),
                "train_total": float(tr["total"]) if tr.get("total") is not None else float("nan"),
                "L_data": float(tr["L_data"]) if tr.get("L_data") is not None else float("nan"),
                "L_modal": float(tr["L_modal"]) if tr.get("L_modal") is not None else float("nan"),
                "L_eos": float(tr["L_eos"]) if tr.get("L_eos") is not None else float("nan"),
                "L_mass": float(tr["L_mass"]) if tr.get("L_mass") is not None else float("nan"),
                "L_grad": float(tr["L_grad"]) if tr.get("L_grad") is not None else float("nan"),
                "grad_norm_mean": (
                    float(tr["grad_norm_mean"])
                    if tr.get("grad_norm_mean") is not None
                    else float("nan")
                ),
            }
        )

    epochs_df = (
        pd.DataFrame(rows, columns=list(_HISTORY_DF_COLUMNS))
        if rows
        else pd.DataFrame(columns=list(_HISTORY_DF_COLUMNS))
    )
    return {
        "arch": str(doc.get("arch") or ""),
        "best_epoch": int(doc.get("best_epoch") or 0),
        "best_j_hpo": best_j,
        "hparams": dict(doc.get("hparams") or {}),
        "epochs_df": epochs_df,
    }


def load_calibration_bundle(bundle: CalibrationBenchBundle) -> Dict[str, Any]:
    """Load calibration leaderboard DataFrame + optional decision & Phase-A JSON reports."""
    lb_df = pd.DataFrame()
    if bundle.leaderboard_path.is_file():
        try:
            lb_df = pd.read_csv(bundle.leaderboard_path)
        except Exception:
            lb_df = pd.DataFrame()
    return {
        "leaderboard_df": lb_df,
        "decision_report": _read_json_safe(bundle.decision_report_path),
        "phase_a": _read_json_safe(bundle.phase_a_path),
    }


def _resolve_event_family(
    scenario_id: str,
    split: str,
    scenario_meta: Optional[Mapping[str, Mapping[str, Any]]],
) -> str:
    if scenario_meta is not None:
        rec = scenario_meta.get(scenario_id)
        if rec is not None:
            fam = rec.get("event_family")
            if fam is not None and str(fam).strip():
                return str(fam)
    return _OOD_SPLIT_TO_EVENT_FAMILY.get(split, "unknown")


def load_prediction_catalog(
    parquet_path: Union[str, Path],
    scenario_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> pd.DataFrame:
    """Read lightweight metadata columns from a predictions Parquet and attach ``event_family``."""
    p = Path(parquet_path)
    base_cols = ["scenario_id", "t0_s", "split", "window_class", "model_name"]
    if not p.is_file():
        return pd.DataFrame(columns=[*base_cols, "event_family", "t0_h"])

    pf = pq.ParquetFile(p, memory_map=False)
    avail = set(pf.schema_arrow.names)
    read_cols = [c for c in base_cols if c in avail]
    if not read_cols:
        return pd.DataFrame(columns=[*base_cols, "event_family", "t0_h"])

    table = pq.read_table(p, columns=read_cols, use_threads=False)
    df = table.to_pandas()
    del table
    _release_native_memory()

    for col in base_cols:
        if col not in df.columns:
            df[col] = 0 if col == "t0_s" else ""

    sids = df["scenario_id"].astype(str).tolist()
    splits = df["split"].astype(str).tolist()
    df["event_family"] = [
        _resolve_event_family(sid, sp, scenario_meta) for sid, sp in zip(sids, splits)
    ]
    df["t0_s"] = df["t0_s"].astype(np.int64)
    df["t0_h"] = df["t0_s"] // 3600
    return df


def load_predictions_for_windows(
    parquet_path: Union[str, Path],
    keys: Sequence[Tuple[str, int]],
    split: str,
    models: Sequence[str],
) -> Dict[str, Dict[Tuple[str, int], Dict[str, Any]]]:
    """Load unpacked prediction trajectories for selected ``(scenario_id, t0_s)`` windows."""
    p = Path(parquet_path)
    if not p.is_file() or not keys or not models:
        return {}

    key_set: Set[Tuple[str, int]] = {(str(s), int(t)) for s, t in keys}
    model_set: Set[str] = {str(m) for m in models}
    unique_sids = sorted({s for s, _ in key_set})

    pf = pq.ParquetFile(p, memory_map=False)
    avail = set(pf.schema_arrow.names)
    footer = _decode_kv_metadata(pf.schema_arrow.metadata)
    footer.update(_decode_kv_metadata(pf.metadata.metadata))
    lf_meta = int(footer.get("sml.forecast_lf") or 168)

    filters: List[Tuple[str, str, Any]] = []
    if "split" in avail:
        filters.append(("split", "=", str(split)))
    if "model_name" in avail:
        filters.append(("model_name", "in", sorted(model_set)))
    if "scenario_id" in avail and unique_sids:
        filters.append(("scenario_id", "in", unique_sids))

    want_cols = [
        "scenario_id",
        "t0_s",
        "model_name",
        "P_ends_pred",
        "linepack_pred_kg",
        "alpha_eps_hat",
        "k_c_hat",
        "eps_drift_hat",
    ]
    read_cols = [c for c in want_cols if c in avail]
    table = pq.read_table(
        p,
        columns=read_cols,
        filters=filters if filters else None,
        use_threads=False,
    )
    if table.num_rows == 0:
        del table
        _release_native_memory()
        return {}

    sids = table.column("scenario_id").to_pylist()
    t0s = table.column("t0_s").to_pylist()
    mnames = (
        table.column("model_name").to_pylist()
        if "model_name" in avail
        else [next(iter(model_set))] * table.num_rows
    )
    p_preds = table.column("P_ends_pred").to_pylist() if "P_ends_pred" in avail else None
    lp_preds = table.column("linepack_pred_kg").to_pylist() if "linepack_pred_kg" in avail else None
    a_hats = table.column("alpha_eps_hat").to_pylist() if "alpha_eps_hat" in avail else None
    kc_hats = table.column("k_c_hat").to_pylist() if "k_c_hat" in avail else None
    dr_hats = table.column("eps_drift_hat").to_pylist() if "eps_drift_hat" in avail else None

    out: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    for i, (sid, t0_raw, mname) in enumerate(zip(sids, t0s, mnames)):
        key = (str(sid), int(t0_raw))
        m_str = str(mname)
        if key not in key_set or m_str not in model_set:
            continue
        p_arr = np.empty((lf_meta, 2), dtype=np.float64)
        if p_preds is not None and p_preds[i] is not None:
            flat = np.asarray(p_preds[i], dtype=np.float64)
            lf = flat.size // 2 if flat.size != 2 * lf_meta else lf_meta
            p_arr = flat.reshape(lf, 2).copy()
        else:
            p_arr.fill(np.nan)

        if lp_preds is not None and lp_preds[i] is not None:
            lp_arr = np.asarray(lp_preds[i], dtype=np.float64).reshape(-1).copy()
        else:
            lp_arr = np.full((p_arr.shape[0],), np.nan, dtype=np.float64)

        out.setdefault(m_str, {})[key] = {
            "P_ends_pred": p_arr,
            "linepack_pred_kg": lp_arr,
            "alpha_eps_hat": _to_python_scalar(a_hats[i]) if a_hats is not None else None,
            "k_c_hat": _to_python_scalar(kc_hats[i]) if kc_hats is not None else None,
            "eps_drift_hat": _to_python_scalar(dr_hats[i]) if dr_hats is not None else None,
        }

    del table
    _release_native_memory()
    return out


def load_shard_truth_for_windows(
    proj_dir: Union[str, Path],
    split: str,
    keys: Sequence[Tuple[str, int]],
    include_future: bool = True,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Read ground-truth window tensors from ``shards/<split>/shard_*.parquet``."""
    split_dir = Path(proj_dir) / "shards" / str(split)
    if not split_dir.is_dir() or not keys:
        return {}

    shard_files = sorted(split_dir.glob("shard_*.parquet"))
    if not shard_files:
        return {}

    key_set: Set[Tuple[str, int]] = {(str(s), int(t)) for s, t in keys}
    unique_sids = sorted({s for s, _ in key_set})

    want_cols = ["scenario_id", "t0_s", "X_hist", "P_0_ends", "window_class", "a_tau"]
    if include_future:
        want_cols.extend(["P_ends_fut", "U_fut", "linepack_kg"])

    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for sf in shard_files:
        pf = pq.ParquetFile(sf, memory_map=False)
        avail = set(pf.schema_arrow.names)
        footer = _decode_kv_metadata(pf.schema_arrow.metadata)
        footer.update(_decode_kv_metadata(pf.metadata.metadata))
        lh_meta = int(footer.get("sml.lookback_lh") or 13)
        lf_meta = int(footer.get("sml.forecast_lf") or 168)

        read_cols = [c for c in want_cols if c in avail]
        if "scenario_id" not in read_cols or "t0_s" not in read_cols:
            continue

        table = pq.read_table(
            sf,
            columns=read_cols,
            filters=[("scenario_id", "in", unique_sids)],
            use_threads=False,
        )
        if table.num_rows == 0:
            del table
            continue

        sids = table.column("scenario_id").to_pylist()
        t0s = table.column("t0_s").to_pylist()
        x_hist_col = table.column("X_hist").to_pylist() if "X_hist" in avail else None
        p0_col = table.column("P_0_ends").to_pylist() if "P_0_ends" in avail else None
        wc_col = table.column("window_class").to_pylist() if "window_class" in avail else None
        atau_col = table.column("a_tau").to_pylist() if "a_tau" in avail else None
        pf_col = table.column("P_ends_fut").to_pylist() if include_future and "P_ends_fut" in avail else None
        uf_col = table.column("U_fut").to_pylist() if include_future and "U_fut" in avail else None
        lp_col = table.column("linepack_kg").to_pylist() if include_future and "linepack_kg" in avail else None

        for i, (sid, t0_raw) in enumerate(zip(sids, t0s)):
            key = (str(sid), int(t0_raw))
            if key not in key_set:
                continue

            if x_hist_col is not None and x_hist_col[i] is not None:
                x_flat = np.asarray(x_hist_col[i], dtype=np.float64)
                lh = x_flat.size // 6 if x_flat.size != 6 * lh_meta else lh_meta
                x_hist = x_flat.reshape(lh, 6).copy()
            else:
                x_hist = np.full((lh_meta, 6), np.nan, dtype=np.float64)

            if p0_col is not None and p0_col[i] is not None:
                p0_arr = np.asarray(p0_col[i], dtype=np.float64).reshape(-1).copy()
            else:
                p0_arr = np.full((2,), np.nan, dtype=np.float64)

            rec: Dict[str, Any] = {
                "X_hist": x_hist,
                "P_0_ends": p0_arr,
                "window_class": str(wc_col[i]) if wc_col is not None and wc_col[i] is not None else "",
                "a_tau": float(atau_col[i]) if atau_col is not None and atau_col[i] is not None else float("nan"),
            }

            if include_future:
                if pf_col is not None and pf_col[i] is not None:
                    pf_flat = np.asarray(pf_col[i], dtype=np.float64)
                    lf = pf_flat.size // 2 if pf_flat.size != 2 * lf_meta else lf_meta
                    rec["P_ends_fut"] = pf_flat.reshape(lf, 2).copy()
                else:
                    rec["P_ends_fut"] = None

                if uf_col is not None and uf_col[i] is not None:
                    uf_flat = np.asarray(uf_col[i], dtype=np.float64)
                    lf_u = uf_flat.size // 4 if uf_flat.size != 4 * lf_meta else lf_meta
                    rec["U_fut"] = uf_flat.reshape(lf_u, 4).copy()
                else:
                    rec["U_fut"] = None

                if lp_col is not None and lp_col[i] is not None:
                    rec["linepack_kg"] = np.asarray(lp_col[i], dtype=np.float64).reshape(-1).copy()
                else:
                    rec["linepack_kg"] = None

            out[key] = rec

        del table
        if len(out) >= len(key_set):
            break

    _release_native_memory()
    return out


# ---------------------------------------------------------------------------
# Near-t0 Whip Analytics & Event Window Selection
# ---------------------------------------------------------------------------


def _empty_whip_analytics() -> Dict[str, Any]:
    return {
        "n_windows": 0,
        "by_model": {},
        "by_event_df": pd.DataFrame(columns=list(_BY_EVENT_COLUMNS)),
        "window_ranking_df": pd.DataFrame(columns=list(_WINDOW_RANKING_COLUMNS)),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return float("nan")
    xm = x[mask]
    ym = y[mask]
    sx = float(np.std(xm))
    sy = float(np.std(ym))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xm, ym)[0, 1])


def _extract_fixed_list_2d(col: pa.ChunkedArray, width: int) -> np.ndarray:
    n = len(col)
    if n == 0:
        return np.empty((0, width), dtype=np.float64)
    arr = col.combine_chunks()
    vals = arr.values.to_numpy(zero_copy_only=False)
    return np.asarray(vals, dtype=np.float64).reshape(n, width)


def _read_shard_arrays_for_split(
    proj_dir: Union[str, Path],
    split: str,
    unique_sids: Sequence[str],
    *,
    include_future: bool,
) -> Tuple[Dict[Tuple[str, int], int], np.ndarray, Optional[np.ndarray], List[str], np.ndarray]:
    """Bulk-read shard arrays into compact numpy matrices indexed by ``(sid, t0_s)``."""
    split_dir = Path(proj_dir) / "shards" / str(split)
    if not split_dir.is_dir() or not unique_sids:
        return {}, np.empty((0, 2), dtype=np.float64), None, [], np.empty((0,), dtype=np.float64)

    shard_files = sorted(split_dir.glob("shard_*.parquet"))
    key_to_idx: Dict[Tuple[str, int], int] = {}
    p0_parts: List[np.ndarray] = []
    pf_parts: List[np.ndarray] = []
    wc_list: List[str] = []
    atau_parts: List[np.ndarray] = []
    offset = 0

    for sf in shard_files:
        pf = pq.ParquetFile(sf, memory_map=False)
        avail = set(pf.schema_arrow.names)
        cols = ["scenario_id", "t0_s", "P_0_ends"]
        if "window_class" in avail:
            cols.append("window_class")
        if "a_tau" in avail:
            cols.append("a_tau")
        if include_future and "P_ends_fut" in avail:
            cols.append("P_ends_fut")

        tbl = pq.read_table(
            sf,
            columns=cols,
            filters=[("scenario_id", "in", list(unique_sids))],
            use_threads=False,
        )
        n_rows = tbl.num_rows
        if n_rows == 0:
            del tbl
            continue

        sids = tbl.column("scenario_id").to_pylist()
        t0s = tbl.column("t0_s").to_pylist()
        for local_i, (sid, t0_raw) in enumerate(zip(sids, t0s)):
            key_to_idx[(str(sid), int(t0_raw))] = offset + local_i
        offset += n_rows

        p0_parts.append(_extract_fixed_list_2d(tbl.column("P_0_ends"), 2))
        if include_future and "P_ends_fut" in avail:
            width_pf = int(pf.schema_arrow.field("P_ends_fut").type.list_size)
            pf_parts.append(_extract_fixed_list_2d(tbl.column("P_ends_fut"), width_pf))
        if "window_class" in avail:
            wc_list.extend(str(v or "") for v in tbl.column("window_class").to_pylist())
        else:
            wc_list.extend([""] * n_rows)
        if "a_tau" in avail:
            atau_parts.append(tbl.column("a_tau").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64))
        else:
            atau_parts.append(np.full((n_rows,), np.nan, dtype=np.float64))
        del tbl

    if offset == 0:
        return {}, np.empty((0, 2), dtype=np.float64), None, [], np.empty((0,), dtype=np.float64)

    p0_all = np.vstack(p0_parts)
    pf_all: Optional[np.ndarray] = None
    if include_future and pf_parts:
        raw_pf = np.vstack(pf_parts)
        pf_all = raw_pf.reshape(raw_pf.shape[0], -1, 2)
    atau_all = np.concatenate(atau_parts)
    return key_to_idx, p0_all, pf_all, wc_list, atau_all


def compute_near_t0_whip_analytics(
    parquet_path: Union[str, Path],
    scada_proj_dir: Optional[Union[str, Path]],
    clean_proj_dir: Optional[Union[str, Path]],
    scenario_meta: Optional[Mapping[str, Mapping[str, Any]]],
    *,
    split: str = "test",
    models: Sequence[str] = ("pi_gru", "pi_lstm", "fno_film", "transformer"),
    max_horizon_h: int = 24,
    event_families: Optional[Sequence[str]] = None,
    window_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute near-t0 whip RMSE curves, dp0 correlations, event matrix, and window ranking."""
    p = Path(parquet_path)
    if scada_proj_dir is None or not p.is_file() or not models:
        return _empty_whip_analytics()

    scada_root = Path(scada_proj_dir)
    if not (scada_root / "shards" / str(split)).is_dir():
        return _empty_whip_analytics()

    pf_pred = pq.ParquetFile(p, memory_map=False)
    avail = set(pf_pred.schema_arrow.names)
    if not {"scenario_id", "t0_s", "P_ends_pred"}.issubset(avail):
        return _empty_whip_analytics()

    model_list = [str(m) for m in models]
    filters: List[Tuple[str, str, Any]] = []
    if "split" in avail:
        filters.append(("split", "=", str(split)))
    if "model_name" in avail:
        filters.append(("model_name", "in", model_list))

    read_cols = [c for c in ("scenario_id", "t0_s", "window_class", "model_name", "P_ends_pred") if c in avail]
    tbl_pred = pq.read_table(p, columns=read_cols, filters=filters if filters else None, use_threads=False)
    if tbl_pred.num_rows == 0:
        del tbl_pred
        _release_native_memory()
        return _empty_whip_analytics()

    pred_sids = [str(v) for v in tbl_pred.column("scenario_id").to_pylist()]
    pred_t0s = [int(v) for v in tbl_pred.column("t0_s").to_pylist()]
    pred_wcs = (
        [str(v or "") for v in tbl_pred.column("window_class").to_pylist()]
        if "window_class" in avail
        else [""] * tbl_pred.num_rows
    )
    pred_models = (
        [str(v) for v in tbl_pred.column("model_name").to_pylist()]
        if "model_name" in avail
        else [model_list[0]] * tbl_pred.num_rows
    )
    pred_fams = [_resolve_event_family(sid, str(split), scenario_meta) for sid in pred_sids]

    width_pred = int(pf_pred.schema_arrow.field("P_ends_pred").type.list_size)
    pred_arr = _extract_fixed_list_2d(tbl_pred.column("P_ends_pred"), width_pred).reshape(
        tbl_pred.num_rows, -1, 2
    )
    del tbl_pred

    fam_filter = set(str(f) for f in event_families) if event_families is not None else None
    wc_filter = set(str(w) for w in window_classes) if window_classes is not None else None
    model_set = set(model_list)

    keep_indices: List[int] = []
    unique_sids_set: Set[str] = set()
    for i in range(len(pred_sids)):
        if pred_models[i] not in model_set:
            continue
        if fam_filter is not None and pred_fams[i] not in fam_filter:
            continue
        if wc_filter is not None and pred_wcs[i] not in wc_filter:
            continue
        keep_indices.append(i)
        unique_sids_set.add(pred_sids[i])

    if not keep_indices:
        _release_native_memory()
        return _empty_whip_analytics()

    unique_sids = sorted(unique_sids_set)
    scada_idx, p0_scada, pf_scada, scada_wcs, scada_atau = _read_shard_arrays_for_split(
        scada_root, str(split), unique_sids, include_future=True
    )
    if pf_scada is None or len(scada_idx) == 0:
        _release_native_memory()
        return _empty_whip_analytics()

    has_clean = False
    clean_idx: Dict[Tuple[str, int], int] = {}
    p0_clean = np.empty((0, 2), dtype=np.float64)
    if clean_proj_dir is not None and (Path(clean_proj_dir) / "shards" / str(split)).is_dir():
        clean_idx, p0_clean, _, _, _ = _read_shard_arrays_for_split(
            clean_proj_dir, str(split), unique_sids, include_future=False
        )
        has_clean = len(clean_idx) > 0

    lf = min(pred_arr.shape[1], pf_scada.shape[1])
    h_max = max(1, min(int(max_horizon_h), lf))

    # Group kept prediction rows by model
    model_rows: Dict[str, List[Tuple[int, int, Optional[int], str, str, int]]] = {}
    matched_windows: Dict[Tuple[str, int], Tuple[int, Optional[int], str, str]] = {}
    for pred_i in keep_indices:
        key = (pred_sids[pred_i], pred_t0s[pred_i])
        s_i = scada_idx.get(key)
        if s_i is None:
            continue
        c_i = clean_idx.get(key) if has_clean else None
        wc_val = pred_wcs[pred_i] or scada_wcs[s_i]
        fam_val = pred_fams[pred_i]
        model_rows.setdefault(pred_models[pred_i], []).append(
            (pred_i, s_i, c_i, fam_val, wc_val, pred_t0s[pred_i])
        )
        if key not in matched_windows:
            matched_windows[key] = (s_i, c_i, fam_val, wc_val)

    if not matched_windows:
        _release_native_memory()
        return _empty_whip_analytics()

    # Window-level aggregates (mean_rmse_bar & max_h1_abs_err_bar across models)
    win_rmse_sum: Dict[Tuple[str, int], float] = {}
    win_rmse_cnt: Dict[Tuple[str, int], int] = {}
    win_h1_max: Dict[Tuple[str, int], float] = {}

    by_model: Dict[str, Dict[str, Any]] = {}
    by_event_rows: List[Dict[str, Any]] = []

    for m_name in model_list:
        recs = model_rows.get(m_name)
        if not recs:
            continue
        p_idx = np.array([r[0] for r in recs], dtype=np.int64)
        s_idx = np.array([r[1] for r in recs], dtype=np.int64)
        c_idx_list = [r[2] for r in recs]
        fams_m = np.array([r[3] for r in recs], dtype=object)

        err = pred_arr[p_idx, :lf, :] - pf_scada[s_idx, :lf, :]
        sq_err = err ** 2

        rmse_in_raw = np.sqrt(np.mean(sq_err[:, :h_max, 0], axis=0))
        rmse_out_raw = np.sqrt(np.mean(sq_err[:, :h_max, 1], axis=0))

        # Per-window error summary
        win_rmse = np.sqrt(np.mean(sq_err, axis=(1, 2)))
        h1_abs = np.maximum(np.abs(err[:, 0, 0]), np.abs(err[:, 0, 1]))
        for local_k, r in enumerate(recs):
            w_key = (pred_sids[r[0]], pred_t0s[r[0]])
            val_r = float(win_rmse[local_k])
            val_h1 = float(h1_abs[local_k])
            win_rmse_sum[w_key] = win_rmse_sum.get(w_key, 0.0) + val_r
            win_rmse_cnt[w_key] = win_rmse_cnt.get(w_key, 0) + 1
            if w_key not in win_h1_max or val_h1 > win_h1_max[w_key]:
                win_h1_max[w_key] = val_h1

        valid_clean_pos = [k for k, ci in enumerate(c_idx_list) if ci is not None]
        dp0_full = np.full((len(recs), 2), np.nan, dtype=np.float64)
        if valid_clean_pos:
            vc_arr = np.array(valid_clean_pos, dtype=np.int64)
            ci_arr = np.array([c_idx_list[k] for k in valid_clean_pos], dtype=np.int64)
            dp0_full[vc_arr] = p0_scada[s_idx[vc_arr]] - p0_clean[ci_arr]
            dp0_valid = dp0_full[vc_arr]
            p0_noise_rmse_in: Optional[float] = float(np.sqrt(np.mean(dp0_valid[:, 0] ** 2)))
            p0_noise_rmse_out: Optional[float] = float(np.sqrt(np.mean(dp0_valid[:, 1] ** 2)))
            err_dep0_vc = err[vc_arr, :h_max, :] - dp0_valid[:, None, :]
            rmse_in_dep0: Optional[np.ndarray] = np.sqrt(np.mean(err_dep0_vc[:, :, 0] ** 2, axis=0))
            rmse_out_dep0: Optional[np.ndarray] = np.sqrt(np.mean(err_dep0_vc[:, :, 1] ** 2, axis=0))
            corr_in: Optional[float] = _safe_pearson(err[vc_arr, 0, 0], dp0_valid[:, 0])
            corr_out: Optional[float] = _safe_pearson(err[vc_arr, 0, 1], dp0_valid[:, 1])
        else:
            p0_noise_rmse_in = None
            p0_noise_rmse_out = None
            rmse_in_dep0 = None
            rmse_out_dep0 = None
            corr_in = None
            corr_out = None

        by_model[m_name] = {
            "n_windows": int(len(recs)),
            "rmse_in_raw": rmse_in_raw,
            "rmse_out_raw": rmse_out_raw,
            "p0_noise_rmse_in": p0_noise_rmse_in,
            "p0_noise_rmse_out": p0_noise_rmse_out,
            "rmse_in_dep0": rmse_in_dep0,
            "rmse_out_dep0": rmse_out_dep0,
            "corr_h1_dp0_in": corr_in,
            "corr_h1_dp0_out": corr_out,
        }

        h6_end = min(6, lf)
        h24_end = min(24, lf)
        for fam in sorted(set(fams_m.tolist())):
            f_mask = fams_m == fam
            sq_f = sq_err[f_mask]
            dp_f = dp0_full[f_mask]
            err_f = err[f_mask]
            v_dp = np.isfinite(dp_f[:, 0]) & np.isfinite(dp_f[:, 1])
            if int(np.sum(v_dp)) > 0:
                h1_in_dep0 = float(np.sqrt(np.mean((err_f[v_dp, 0, 0] - dp_f[v_dp, 0]) ** 2)))
                h1_out_dep0 = float(np.sqrt(np.mean((err_f[v_dp, 0, 1] - dp_f[v_dp, 1]) ** 2)))
            else:
                h1_in_dep0 = float("nan")
                h1_out_dep0 = float("nan")

            by_event_rows.append(
                {
                    "model_name": m_name,
                    "event_family": str(fam),
                    "n_windows": int(np.sum(f_mask)),
                    "h1_in": float(np.sqrt(np.mean(sq_f[:, 0, 0]))),
                    "h1_out": float(np.sqrt(np.mean(sq_f[:, 0, 1]))),
                    "h6_in": float(np.sqrt(np.mean(sq_f[:, :h6_end, 0]))),
                    "h6_out": float(np.sqrt(np.mean(sq_f[:, :h6_end, 1]))),
                    "h24_in": float(np.sqrt(np.mean(sq_f[:, :h24_end, 0]))),
                    "h24_out": float(np.sqrt(np.mean(sq_f[:, :h24_end, 1]))),
                    "full_in": float(np.sqrt(np.mean(sq_f[:, :, 0]))),
                    "full_out": float(np.sqrt(np.mean(sq_f[:, :, 1]))),
                    "h1_in_dep0": h1_in_dep0,
                    "h1_out_dep0": h1_out_dep0,
                }
            )

    # Window ranking table
    ranking_rows: List[Dict[str, Any]] = []
    h24_slice = min(24, lf)
    h48_slice = min(48, lf)
    for (sid, t0_s), (s_i, c_i, fam_val, wc_val) in matched_windows.items():
        pf_w = pf_scada[s_i, :lf, :]
        pf24 = pf_w[:h24_slice]
        pf48 = pf_w[:h48_slice]
        early_slope = float(np.max(np.abs(np.diff(pf24, axis=0)))) if pf24.shape[0] >= 2 else 0.0
        early_swing = float(np.max(np.ptp(pf24, axis=0))) if pf24.shape[0] >= 1 else 0.0
        swing48 = float(np.max(np.ptp(pf48, axis=0))) if pf48.shape[0] >= 1 else 0.0
        wc_bonus = (
            2.0 if wc_val == "heavy_transient" else (1.0 if wc_val == "mild_transient" else 0.0)
        )
        sharpness = 2.0 * early_slope + 0.8 * early_swing + 0.3 * swing48 + wc_bonus

        if c_i is not None:
            dp0_in = float(p0_scada[s_i, 0] - p0_clean[c_i, 0])
            dp0_out = float(p0_scada[s_i, 1] - p0_clean[c_i, 1])
        else:
            dp0_in = float("nan")
            dp0_out = float("nan")

        cnt = max(1, win_rmse_cnt.get((sid, t0_s), 1))
        ranking_rows.append(
            {
                "scenario_id": sid,
                "t0_s": int(t0_s),
                "t0_h": int(t0_s) // 3600,
                "event_family": fam_val,
                "window_class": wc_val,
                "a_tau": float(scada_atau[s_i]),
                "sharpness_score": float(sharpness),
                "swing48_bar": float(swing48),
                "dp0_in_bar": dp0_in,
                "dp0_out_bar": dp0_out,
                "mean_rmse_bar": float(win_rmse_sum.get((sid, t0_s), 0.0) / cnt),
                "max_h1_abs_err_bar": float(win_h1_max.get((sid, t0_s), 0.0)),
            }
        )

    by_event_df = (
        pd.DataFrame(by_event_rows, columns=list(_BY_EVENT_COLUMNS))
        if by_event_rows
        else pd.DataFrame(columns=list(_BY_EVENT_COLUMNS))
    )
    window_ranking_df = (
        pd.DataFrame(ranking_rows, columns=list(_WINDOW_RANKING_COLUMNS))
        .sort_values(["sharpness_score", "mean_rmse_bar"], ascending=[False, False])
        .reset_index(drop=True)
        if ranking_rows
        else pd.DataFrame(columns=list(_WINDOW_RANKING_COLUMNS))
    )

    _release_native_memory()
    return {
        "n_windows": len(matched_windows),
        "by_model": by_model,
        "by_event_df": by_event_df,
        "window_ranking_df": window_ranking_df,
    }


def select_event_windows(
    window_ranking_df: pd.DataFrame,
    event_families: Sequence[str],
    strategy: str = "sharpest_near_t0",
    rank_index: int = 0,
) -> Dict[str, Tuple[str, int]]:
    """Select one representative ``(scenario_id, t0_s)`` window per event family."""
    if window_ranking_df.empty or not event_families:
        return {}

    strat = str(strategy or "sharpest_near_t0").strip().lower()
    out: Dict[str, Tuple[str, int]] = {}

    for fam in event_families:
        sub = window_ranking_df[window_ranking_df["event_family"].astype(str) == str(fam)]
        if sub.empty:
            continue

        if strat == "worst_rmse":
            ordered = sub.sort_values("mean_rmse_bar", ascending=False)
            idx = max(0, min(int(rank_index), len(ordered) - 1))
        elif strat == "largest_swing":
            ordered = sub.sort_values("swing48_bar", ascending=False)
            idx = max(0, min(int(rank_index), len(ordered) - 1))
        elif strat == "largest_dp0_noise":
            dp_max = np.maximum(
                sub["dp0_in_bar"].abs().fillna(0.0).to_numpy(),
                sub["dp0_out_bar"].abs().fillna(0.0).to_numpy(),
            )
            ordered = sub.assign(_dp0_max=dp_max).sort_values("_dp0_max", ascending=False)
            idx = max(0, min(int(rank_index), len(ordered) - 1))
        elif strat == "median_rmse":
            ordered = sub.sort_values("mean_rmse_bar", ascending=True)
            idx = max(0, min((len(ordered) // 2) + int(rank_index), len(ordered) - 1))
        else:
            ordered = sub.sort_values("sharpness_score", ascending=False)
            idx = max(0, min(int(rank_index), len(ordered) - 1))

        row = ordered.iloc[idx]
        out[str(fam)] = (str(row["scenario_id"]), int(row["t0_s"]))

    return out


def discover_gallery_assets(bundle: FinalBenchmarkBundle) -> Dict[str, List[Path]]:
    """Return sorted lists of publication PNG figures, diagnostics, and LaTeX tables."""
    figs = (
        sorted(bundle.figures_dir.glob("*.png"), key=lambda p: p.name)
        if bundle.figures_dir is not None and bundle.figures_dir.is_dir()
        else []
    )
    diag = (
        sorted(bundle.event_diag_dir.glob("*.png"), key=lambda p: p.name)
        if bundle.event_diag_dir is not None and bundle.event_diag_dir.is_dir()
        else []
    )
    tex = (
        sorted(bundle.latex_dir.glob("*.tex"), key=lambda p: p.name)
        if bundle.latex_dir is not None and bundle.latex_dir.is_dir()
        else []
    )
    return {
        "figures_300dpi": figs,
        "event_diagnostics": diag,
        "latex_tables": tex,
    }


__all__ = [
    "BenchmarkInventory",
    "CalibrationBenchBundle",
    "FinalBenchmarkBundle",
    "TrainingRunBundle",
    "compute_near_t0_whip_analytics",
    "discover_benchmark_bundles",
    "discover_gallery_assets",
    "find_paired_projections",
    "load_calibration_bundle",
    "load_master_leaderboard",
    "load_master_scorecard",
    "load_pool_event_family_map",
    "load_prediction_catalog",
    "load_predictions_for_windows",
    "load_shard_truth_for_windows",
    "load_training_history",
    "select_event_windows",
]

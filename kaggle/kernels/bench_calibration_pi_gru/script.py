"""Kaggle GPU Zero-Retraining Calibration Benchmark & Forensic Diagnostics Kernel (SPEC-CAL-BENCH-V1.0).

Mounts:
  - ``pipetwin-v4-1-prod8k-scada`` (sealed 8k dataset)
  - ``pipetwin-train-lib`` (v2.2 library including ``pipetwin_train.calibration_bench``)
  - ``pipetwin-v4-1-train-pi-gru`` (frozen Stage-B PI-GRU ``checkpoint_best.pt``,
    ``predictions_eval.parquet``, ``eval_scorecard.json``)

Optional environment overrides:
  PIPETWIN_LIB_DIR            Path to pipetwin-train-lib
  PIPETWIN_DATA_DIR           Explicit Phase-2 dataset directory override
  PIPETWIN_WORK_DIR           Output directory (default: /kaggle/working)
  PIPETWIN_INPUT_ROOT         Kaggle input root (default: /kaggle/input)
  PIPETWIN_TRAIN_OUTPUT_DIR   Explicit directory holding checkpoint_best.pt & predictions_eval.parquet
  PIPETWIN_BENCH_SMOKE        Set to 1 to run 10 scenarios/suite smoke subset (default: 0)
  PIPETWIN_BENCH_METHODS      Comma-separated subset of M0..M7 (default: all 8)
  PIPETWIN_REUSE_M0_OOD       Set to 1 to reuse cached Stage-B M0 OOD outputs (default: 1)
  PIPETWIN_ALLOW_CPU_FALLBACK Set to 1 for offline CPU dry runs
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import sys

KERNEL_SLUG: str = "pipetwin-v4-1-bench-calibration-pi-gru"


def _prepend_import_path(root: str) -> None:
    if root not in sys.path:
        sys.path.insert(0, root)
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    if root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root, *parts]) if parts else root


def _attach_train_lib() -> None:
    here_parents = Path(__file__).resolve().parents
    candidates = [
        os.environ.get("PIPETWIN_LIB_DIR", ""),
        "/kaggle/input/pipetwin-train-lib",
        *sorted(glob.glob("/kaggle/input/datasets/*/pipetwin-train-lib")),
        str(here_parents[2] / "lib") if len(here_parents) > 2 else "",
    ]
    for path in candidates:
        if not path or not os.path.isdir(path):
            continue
        p = Path(path)
        if (p / "pipetwin_train" / "__init__.py").is_file():
            _prepend_import_path(str(p))
            return
        if (p / "__init__.py").is_file() and (p / "models.py").is_file():
            shim_root = Path("/tmp/pipetwin_pkg_root")
            shim_root.mkdir(parents=True, exist_ok=True)
            link_path = shim_root / "pipetwin_train"
            if link_path.is_symlink() and link_path.resolve() != p.resolve():
                link_path.unlink()
            if not link_path.exists():
                link_path.symlink_to(p.resolve(), target_is_directory=True)
            _prepend_import_path(str(shim_root))
            return


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "y", "on")


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    for _stream in (sys.stdout, sys.stderr):
        _reconf = getattr(_stream, "reconfigure", None)
        if callable(_reconf):
            try:
                _reconf(line_buffering=True)
            except Exception:
                pass
    os.environ.setdefault("PIPETWIN_KERNEL_SLUG", KERNEL_SLUG)
    _attach_train_lib()

    from pipetwin_train.calibration_bench import (
        DEFAULT_METHOD_IDS,
        normalize_method_id,
        run_calibration_benchmark,
    )
    from pipetwin_train.persistence import is_kaggle_env, resolve_default_work_dir

    work_dir = resolve_default_work_dir()
    out_dir = work_dir if is_kaggle_env() else (work_dir / "calibration_bench")
    smoke = _env_bool("PIPETWIN_BENCH_SMOKE", False)
    reuse_m0 = _env_bool("PIPETWIN_REUSE_M0_OOD", True)
    allow_cpu = _env_bool("PIPETWIN_ALLOW_CPU_FALLBACK", not is_kaggle_env())

    methods_raw = os.environ.get("PIPETWIN_BENCH_METHODS", "").strip()
    methods = (
        tuple(normalize_method_id(m) for m in methods_raw.split(",") if m.strip())
        if methods_raw
        else DEFAULT_METHOD_IDS
    )

    run_calibration_benchmark(
        data_dir=os.environ.get("PIPETWIN_DATA_DIR") or None,
        input_root=os.environ.get("PIPETWIN_INPUT_ROOT") or "/kaggle/input",
        runs_dir=os.environ.get("PIPETWIN_TRAIN_OUTPUT_DIR") or None,
        output_dir=out_dir,
        methods=methods,
        smoke=smoke,
        reuse_m0_ood=reuse_m0,
        allow_cpu_fallback=allow_cpu,
        verbose=True,
    )


if __name__ == "__main__":
    main()

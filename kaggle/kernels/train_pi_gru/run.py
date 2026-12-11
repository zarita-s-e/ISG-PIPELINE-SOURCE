"""Kaggle GPU Stage-B Training & MHE Evaluation entry script for PI-GRU (SPEC-KAGGLE-TRAIN-V1.0).

Environment overrides (optional):
    PIPETWIN_LIB_DIR            Path to pipetwin-train-lib (default: /kaggle/input/pipetwin-train-lib)
    PIPETWIN_DATA_DIR           Explicit Phase-2 dataset directory override
    PIPETWIN_WORK_DIR           Working/output directory (default: /kaggle/working)
    PIPETWIN_INPUT_ROOT         Kaggle input root (default: /kaggle/input)
    PIPETWIN_PROJECTION_TAG     Projection tag (default: proj_1h_lh13_lf168_modal_scada)
    PIPETWIN_MAX_SESSION_HOURS  Wall-clock watchdog cap in hours (default: 10.5)
    PIPETWIN_STAGE_B_EPOCHS     Maximum Stage-B epochs (default: 80)
    PIPETWIN_BATCH_SIZE         Per-GPU batch size (default: 256; 512 effective on 2x T4 DDP)
    PIPETWIN_RUN_MHE            Set to 1 to run frozen-surrogate L-BFGS MHE (default: 1)
    PIPETWIN_FRESH_START        Set to 1 to skip checkpoint/history restore and start cleanly at ep 001 (0 forces resume)
    PIPETWIN_ALLOW_CPU_FALLBACK Set to 1 for offline CPU dry runs
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import sys

ARCH: str = "pi_gru"
KERNEL_SLUG: str = "pipetwin-v4-1-train-pi-gru"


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
    from pipetwin_train import run_stage_b_kernel

    local_locked = Path(__file__).resolve().with_name("best_hparams_pi_gru.json")
    run_stage_b_kernel(
        arch=ARCH,
        fallback_hparams_path=local_locked if local_locked.is_file() else None,
    )


if __name__ == "__main__":
    main()

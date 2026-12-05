"""Kaggle GPU Stage-B Training & MHE Evaluation entry script for Transformer (SPEC-KAGGLE-TRAIN-V1.0).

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
    PIPETWIN_ALLOW_CPU_FALLBACK Set to 1 for offline CPU dry runs
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import sys

ARCH: str = "transformer"
KERNEL_SLUG: str = "pipetwin-v4-1-train-transformer"


def _attach_train_lib() -> None:
    candidates = [
        os.environ.get("PIPETWIN_LIB_DIR", ""),
        "/kaggle/input/pipetwin-train-lib",
        *sorted(glob.glob("/kaggle/input/datasets/*/pipetwin-train-lib")),
        str(Path(__file__).resolve().parents[2] / "lib"),
    ]
    for path in candidates:
        if path and os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def main() -> None:
    os.environ.setdefault("PIPETWIN_KERNEL_SLUG", KERNEL_SLUG)
    _attach_train_lib()
    from pipetwin_train import run_stage_b_kernel

    run_stage_b_kernel(arch=ARCH)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Local CLI wrapper for the 371-hour Real-SCADA Cold-Start Online Deployment Benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
KAGGLE_LIB_DIR: Path = REPO_ROOT / "kaggle" / "lib"
if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from pipetwin_train.calibration_bench import normalize_method_id  # noqa: E402
from pipetwin_train.scada_online_bench import (  # noqa: E402
    DEFAULT_METHODS,
    run_scada_371h_online_benchmark,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PipeTwin-450 PI-GRU v2.3 371-Hour Real-SCADA Cold-Start Online Deployment Benchmark."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="data/projections_prod/eval_runs/pipetwin-v4-1-train-pi-gru-v2-3/runs/checkpoint_best.pt",
        help="Path to frozen PI-GRU checkpoint_best.pt.",
    )
    parser.add_argument(
        "--projection-dir",
        type=str,
        default="data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
        help="Path to Phase-2 projection directory containing normalization.json and modal_basis.npz.",
    )
    parser.add_argument(
        "--pvt-path",
        type=str,
        default="dist_kaggle/prod8k_scada/gerg2008_pvt_50x50_33ec2b8c.npz",
        help="Path to GERG-2008 PVT lookup .npz table.",
    )
    parser.add_argument(
        "--scada-csv",
        type=str,
        default="data/scada_transient_317h.csv",
        help="Path to 371-hour SCADA transient CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/projections_prod/eval_runs/scada_371h_online_pi_gru_v2_3",
        help="Directory where scorecards, CSVs, figures, and Markdown report will be written.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated calibrator IDs (default: M6_iukf,M6_huber,M5,M4,M3,M2,M7,M0).",
    )
    parser.add_argument(
        "--recal-stride-h",
        type=int,
        default=12,
        help="Online recalibration cadence in hours (default: 12).",
    )
    parser.add_argument(
        "--quad-mode",
        type=str,
        default="trapezoidal",
        choices=("trapezoidal", "point"),
        help="Causal boundary quadrature alignment mode (default: trapezoidal).",
    )
    parser.add_argument(
        "--m0-max-iter",
        type=int,
        default=15,
        help="L-BFGS max_iter for M0 baseline (default: 15).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke subset (M6_iukf, M5; skip M0 and cadence ablation).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG figures.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose progress logs.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    methods = tuple(
        normalize_method_id(m) for m in str(args.methods).split(",") if m.strip()
    )
    scorecard = run_scada_371h_online_benchmark(
        checkpoint_path=args.checkpoint,
        projection_dir=args.projection_dir,
        pvt_path=args.pvt_path,
        scada_csv_path=args.scada_csv,
        output_dir=args.output_dir,
        methods=methods,
        recal_stride_h=int(args.recal_stride_h),
        quad_mode=str(args.quad_mode),
        smoke=bool(args.smoke),
        make_plots=not bool(args.no_plots),
        m0_max_iter=int(args.m0_max_iter),
        verbose=not bool(args.quiet),
    )

    if not args.quiet:
        print("\n[BEST CALIBRATOR]:", scorecard["best_calibrator_id"])
        print("[EXPORTED ARTIFACTS]")
        for k, v in (scorecard.get("exported_paths") or {}).items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

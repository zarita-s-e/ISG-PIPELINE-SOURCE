#!/usr/bin/env python3
"""Local CLI wrapper for PipeTwin-450 Online Calibration Benchmark & Diagnostics (SPEC-CAL-BENCH-V1.0).

Supports rapid local CPU/GPU iteration via ``--smoke`` (10 scenarios per suite)
as well as full 240-scenario benchmark execution across ``test_cal_80``,
``ood_v4_0_corner_mhe``, and ``ood_v4_0_functional_zeroshot``.

Example:
    ./venv/bin/python scripts/run_calibration_bench.py \
        --runs-dir <path/to/stage_b_runs> \
        --projection-dir data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada \
        --output-dir runs/calibration_bench_smoke \
        --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
KAGGLE_LIB_DIR: Path = REPO_ROOT / "kaggle" / "lib"
if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from pipetwin_train.calibration_bench import (  # noqa: E402
    DEFAULT_METHOD_IDS,
    normalize_method_id,
    run_calibration_benchmark,
)


def _default_projection_dir() -> Optional[Path]:
    candidates = [
        REPO_ROOT / "data" / "projections_prod" / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
        REPO_ROOT / "dist_kaggle" / "prod8k_scada" / "pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada",
        REPO_ROOT / "data" / "projections" / "pool-v4.1-pilot__proj_1h_lh13_lf168_modal_scada",
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "normalization.json").is_file():
            return cand
    return None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PipeTwin-450 Online Calibration Benchmark, Forensic Diagnostics & Decision Gate (SPEC-CAL-BENCH-V1.0)."
    )
    parser.add_argument(
        "--projection-dir",
        type=str,
        default=None,
        help="Path to Phase-2 projection directory (defaults to local prod8k_scada or pilot).",
    )
    parser.add_argument(
        "--pvt-path",
        type=str,
        default=None,
        help="Optional explicit path to gerg2008_pvt_50x50_*.npz.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Directory containing frozen Stage-B checkpoint_best.pt, predictions_eval.parquet, eval_scorecard.json.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit path to frozen Stage-B checkpoint_best.pt.",
    )
    parser.add_argument(
        "--predictions-eval",
        type=str,
        default=None,
        help="Explicit path to Stage-B predictions_eval.parquet.",
    )
    parser.add_argument(
        "--eval-scorecard",
        type=str,
        default=None,
        help="Explicit path to Stage-B eval_scorecard.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/calibration_bench",
        help="Directory where decision artifacts will be written.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHOD_IDS),
        help="Comma-separated calibration methodologies to run (default: M0,M1,M2,M3,M4,M5,M6,M7).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast development subset: run first 10 scenarios per suite.",
    )
    parser.add_argument(
        "--max-scenarios",
        type=int,
        default=None,
        help="Optional explicit cap on scenarios per suite (overrides --smoke count of 10).",
    )
    parser.add_argument(
        "--m0-max-iter",
        type=int,
        default=20,
        help="L-BFGS max_iter for M0 baseline and D-1 optimality gap (default: 20).",
    )
    parser.add_argument(
        "--no-reuse-m0-ood",
        action="store_true",
        help="Force fresh execution of M0 on OOD splits instead of reusing cached Stage-B outputs.",
    )
    parser.add_argument(
        "--no-export-parquet",
        action="store_true",
        help="Skip writing calibration_predictions.parquet.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail instead of falling back to CPU if CUDA is unavailable.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose progress logs.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    proj_dir = args.projection_dir
    if proj_dir is None:
        default_proj = _default_projection_dir()
        if default_proj is not None:
            proj_dir = str(default_proj)

    methods = tuple(normalize_method_id(m) for m in str(args.methods).split(",") if m.strip())
    result = run_calibration_benchmark(
        projection_dir=proj_dir,
        pvt_path=args.pvt_path,
        checkpoint_path=args.checkpoint,
        predictions_eval_path=args.predictions_eval,
        eval_scorecard_path=args.eval_scorecard,
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
        methods=methods,
        smoke=bool(args.smoke),
        max_scenarios_per_suite=args.max_scenarios,
        reuse_m0_ood=not bool(args.no_reuse_m0_ood),
        export_predictions_parquet=not bool(args.no_export_parquet),
        allow_cpu_fallback=not bool(args.require_gpu),
        m0_max_iter=int(args.m0_max_iter),
        verbose=not bool(args.quiet),
    )

    if not args.quiet:
        print("[EXPORTED ARTIFACTS]")
        for k, v in (result.get("exported_paths") or {}).items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

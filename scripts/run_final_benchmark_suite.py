#!/usr/bin/env python3
"""Local CLI wrapper for PipeTwin-450 Multi-Architecture Final Benchmark Suite (SPEC-PIPETWIN-V2.3-FINAL).

Evaluates all available frozen Stage-B architectures (``pi_gru``, ``pi_lstm``,
``fno_film``, ``transformer``) across all 6 benchmarking pillars and exports
``master_leaderboard.csv``, ``master_scorecard.json``, ``master_predictions.parquet``,
300-DPI PNG/PDF figures, ``booktabs`` LaTeX tables, and SHA-256 structured logs.

Example:
    ./venv/bin/python scripts/run_final_benchmark_suite.py \\
        --projection-dir data/projections_prod/pool-v4.1-prod-8k__proj_1h_lh13_lf168_modal_scada \\
        --input-root data/projections_prod/eval_runs \\
        --output-dir runs/final_benchmark \\
        --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
KAGGLE_LIB_DIR: Path = REPO_ROOT / "kaggle" / "lib"
if str(KAGGLE_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_LIB_DIR))

from pipetwin_train.benchmark_viz import run_final_multi_arch_benchmark  # noqa: E402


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
        description="PipeTwin-450 Multi-Architecture Final Benchmark & Publication Export (SPEC-PIPETWIN-V2.3-FINAL)."
    )
    parser.add_argument(
        "--projection-dir",
        type=str,
        default=None,
        help="Path to Phase-2 projection directory (defaults to local prod8k_scada or pilot).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional root directory containing Phase-2 projection folder.",
    )
    parser.add_argument(
        "--pvt-path",
        type=str,
        default=None,
        help="Optional explicit path to gerg2008_pvt_50x50_*.npz.",
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="data/projections_prod/eval_runs",
        help="Root directory holding upstream Stage-B kernel outputs.",
    )
    parser.add_argument(
        "--arch-dir",
        action="append",
        default=[],
        help="Explicit arch=dir override (repeatable, e.g. --arch-dir pi_gru=/path/to/runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/final_benchmark",
        help="Directory where final benchmark artifacts will be written.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast development subset: evaluate compact scenario/batch subset.",
    )
    parser.add_argument(
        "--max-scenarios",
        type=int,
        default=None,
        help="Optional explicit cap on scenarios per calibration suite.",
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


def _parse_arch_dir_flags(items: List[str]) -> Optional[Dict[str, str]]:
    out: Dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise SystemExit(f"[ERROR] --arch-dir expects arch=path, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out or None


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    proj_dir = args.projection_dir
    if proj_dir is None and args.data_dir is None:
        default_proj = _default_projection_dir()
        if default_proj is not None:
            proj_dir = str(default_proj)

    result = run_final_multi_arch_benchmark(
        data_dir=args.data_dir,
        projection_dir=proj_dir,
        pvt_path=args.pvt_path,
        input_root=args.input_root,
        arch_dirs=_parse_arch_dir_flags(list(args.arch_dir)),
        output_dir=args.output_dir,
        smoke=bool(args.smoke),
        max_scenarios_per_suite=args.max_scenarios,
        allow_cpu_fallback=not bool(args.require_gpu),
        verbose=not bool(args.quiet),
    )

    if not args.quiet:
        print("[EXPORTED ARTIFACTS]")
        for k, v in (result.get("exported_paths") or {}).items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

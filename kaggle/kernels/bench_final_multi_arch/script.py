"""Kaggle GPU Unified Multi-Architecture Final Benchmark & Publication Kernel (SPEC-PIPETWIN-V2.3-FINAL).

Mounts:
  - ``pipetwin-v4-1-prod8k-scada`` (sealed 8k dataset)
  - ``pipetwin-train-lib`` (v2.4.0 library including ``pipetwin_train.benchmark_viz``)
  - ``pipetwin-v4-1-train-pi-gru``
  - ``pipetwin-v4-1-train-pi-lstm``
  - ``pipetwin-v4-1-train-fno-film``
  - ``pipetwin-v4-1-train-transformer``

Optional environment overrides:
  PIPETWIN_LIB_DIR            Path to pipetwin-train-lib
  PIPETWIN_DATA_DIR           Explicit Phase-2 dataset directory override
  PIPETWIN_WORK_DIR           Output directory (default: /kaggle/working)
  PIPETWIN_INPUT_ROOT         Kaggle input root (default: /kaggle/input)
  PIPETWIN_ARCH_DIRS          Optional JSON object or comma-sep arch=dir overrides
  PIPETWIN_BENCH_SMOKE        Set to 1 to run smoke subset (default: 0)
  PIPETWIN_ALLOW_CPU_FALLBACK Set to 1 for offline CPU dry runs
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sys
from typing import Dict, Optional

KERNEL_SLUG: str = "pipetwin-v4-1-bench-final-multi-arch"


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


def _parse_arch_dirs() -> Optional[Dict[str, str]]:
    raw = os.environ.get("PIPETWIN_ARCH_DIRS", "").strip()
    if not raw:
        return None
    if raw.startswith("{"):
        parsed = json.loads(raw)
        return {str(k): str(v) for k, v in parsed.items()}
    out: Dict[str, str] = {}
    for item in raw.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out or None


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

    from pipetwin_train.benchmark_viz import run_final_multi_arch_benchmark
    from pipetwin_train.persistence import is_kaggle_env, resolve_default_work_dir

    work_dir = resolve_default_work_dir()
    out_dir = work_dir / "runs" / "final_benchmark"
    smoke = _env_bool("PIPETWIN_BENCH_SMOKE", False)
    allow_cpu = _env_bool("PIPETWIN_ALLOW_CPU_FALLBACK", not is_kaggle_env())

    run_final_multi_arch_benchmark(
        data_dir=os.environ.get("PIPETWIN_DATA_DIR") or None,
        input_root=os.environ.get("PIPETWIN_INPUT_ROOT") or "/kaggle/input",
        arch_dirs=_parse_arch_dirs(),
        output_dir=out_dir,
        smoke=smoke,
        allow_cpu_fallback=allow_cpu,
        verbose=True,
    )


if __name__ == "__main__":
    main()

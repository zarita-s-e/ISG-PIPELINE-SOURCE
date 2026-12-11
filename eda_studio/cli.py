"""CLI entry point for `pipepool-studio` / `python -m eda_studio.cli` (SPEC-EDA-V1.0 §5).

Launches the Streamlit workbench (`eda_studio/app.py`) via `subprocess` with
`shell=False`, forwarding repository data/config paths via both CLI passthrough
arguments and `PIPEPOOL_*` environment variables.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from eda_studio import __spec_version__, __title__, __version__

ENV_PHYSICS_POOL_DIR = "PIPEPOOL_PHYSICS_POOL_DIR"
ENV_PROJECTIONS_DIR = "PIPEPOOL_PROJECTIONS_DIR"
ENV_CONFIGS_DIR = "PIPEPOOL_CONFIGS_DIR"
ENV_DEFAULT_VIEW = "PIPEPOOL_DEFAULT_VIEW"

# SPEC-OPS-8K-V1.0 §4.1 concise environment variable aliases
ENV_PIPETWIN_POOL_DIR = "PIPETWIN_POOL_DIR"
ENV_PIPETWIN_PROJ_DIR = "PIPETWIN_PROJ_DIR"
ENV_PIPETWIN_DEFAULT_VIEW = "PIPETWIN_DEFAULT_VIEW"


def _resolve_env_value(
    env: Mapping[str, str],
    primary_key: str,
    alias_key: Optional[str],
    fallback: Optional[str],
) -> Optional[str]:
    """Resolve an environment setting with `PIPEPOOL_*` taking precedence over `PIPETWIN_*`."""
    val = env.get(primary_key)
    if val:
        return str(val)
    if alias_key:
        alias_val = env.get(alias_key)
        if alias_val:
            return str(alias_val)
    return fallback


def _repo_root() -> Path:
    """Return the repository root directory (parent of ``eda_studio/``)."""
    return Path(__file__).resolve().parent.parent


def default_streamlit_python(repo_root: Optional[Path] = None) -> str:
    """Return ``<repo_root>/venv/bin/python`` when it has Streamlit installed, else ``sys.executable``.

    Prevents accidental launch under an incompatible system/conda interpreter
    (such as PyArrow 19 raising ``Repetition level histogram size mismatch`` on
    PyArrow 25.x Physics Pool Parquet files, or older Streamlit lacking
    ``st.grid`` / ``st.menu_button`` / ``st.tabs(on_change=...)``).
    """
    root = Path(repo_root) if repo_root is not None else _repo_root()
    candidates = (
        (root / "venv" / "bin" / "python", root / "venv" / "bin" / "streamlit"),
        (root / "venv" / "Scripts" / "python.exe", root / "venv" / "Scripts" / "streamlit.exe"),
    )
    for py_path, st_path in candidates:
        if py_path.is_file() and os.access(py_path, os.X_OK) and st_path.is_file():
            return str(py_path)
    return str(sys.executable)


def default_app_path() -> Path:
    """Return the absolute path to `eda_studio/app.py`."""
    return Path(__file__).resolve().parent / "app.py"


def build_parser(
    environ: Optional[Mapping[str, str]] = None,
) -> argparse.ArgumentParser:
    """Build the CLI argument parser for `pipepool-studio`."""
    env = environ if environ is not None else os.environ
    default_pool = _resolve_env_value(
        env, ENV_PHYSICS_POOL_DIR, ENV_PIPETWIN_POOL_DIR, "data/physics_pool"
    )
    default_proj = _resolve_env_value(
        env, ENV_PROJECTIONS_DIR, ENV_PIPETWIN_PROJ_DIR, "data/projections"
    )
    default_cfg = _resolve_env_value(env, ENV_CONFIGS_DIR, None, "configs")
    default_view = _resolve_env_value(env, ENV_DEFAULT_VIEW, ENV_PIPETWIN_DEFAULT_VIEW, None)

    parser = argparse.ArgumentParser(
        prog=__title__,
        description=(
            f"PipeTwin-450 Visual EDA, Data QA & Configuration Studio "
            f"({__spec_version__}, v{__version__})"
        ),
    )
    parser.add_argument(
        "--physics-pool-dir",
        type=str,
        default=default_pool,
        help=(
            "Path to the Phase-1 Physics Pool root directory "
            "(env: PIPEPOOL_PHYSICS_POOL_DIR or PIPETWIN_POOL_DIR; default: data/physics_pool)."
        ),
    )
    parser.add_argument(
        "--projections-dir",
        type=str,
        default=default_proj,
        help=(
            "Path to the Phase-2 projections root directory "
            "(env: PIPEPOOL_PROJECTIONS_DIR or PIPETWIN_PROJ_DIR; default: data/projections)."
        ),
    )
    parser.add_argument(
        "--configs-dir",
        type=str,
        default=default_cfg,
        help="Path to the YAML/JSON configurations directory (default: configs).",
    )
    parser.add_argument(
        "--default-view",
        type=str,
        default=default_view,
        help=(
            "Optional Physics Pool view_id to pre-select on startup "
            "(env: PIPEPOOL_DEFAULT_VIEW or PIPETWIN_DEFAULT_VIEW; e.g. pool-v4.1-prod-8k)."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port for the Streamlit server (default: 8501).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Streamlit in headless mode (do not attempt to open a local browser).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{__title__} {__version__} ({__spec_version__})",
    )
    return parser


def build_streamlit_command(
    args: argparse.Namespace,
    *,
    python_executable: Optional[str] = None,
    app_path: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Construct the `shell=False` Streamlit command list and environment overrides.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments from :func:`build_parser`.
    python_executable : str, optional
        Python interpreter used to run ``-m streamlit`` (defaults to
        :func:`default_streamlit_python`, preferring ``<repo_root>/venv/bin/python``).
    app_path : Path, optional
        Path to ``eda_studio/app.py``.

    Returns
    -------
    cmd : list[str]
        Explicit argument list safe for ``subprocess.run(..., shell=False)``.
    env_overrides : dict[str, str]
        Environment variables carrying resolved studio context paths.
    """
    py_exe = str(python_executable or default_streamlit_python())
    target_app = Path(app_path) if app_path is not None else default_app_path()

    port = int(args.port)
    if not (1 <= port <= 65535):
        raise ValueError(f"--port must be in [1, 65535], got {port}")

    pool_dir = str(args.physics_pool_dir)
    proj_dir = str(args.projections_dir)
    cfg_dir = str(args.configs_dir)

    cmd: List[str] = [
        py_exe,
        "-m",
        "streamlit",
        "run",
        str(target_app),
        "--server.port",
        str(port),
    ]
    if bool(args.headless):
        cmd.extend(["--server.headless", "true"])

    # Pass studio context after `--` so Streamlit forwards them to app.py.
    passthrough: List[str] = [
        "--physics-pool-dir",
        pool_dir,
        "--projections-dir",
        proj_dir,
        "--configs-dir",
        cfg_dir,
    ]
    if args.default_view:
        passthrough.extend(["--default-view", str(args.default_view)])

    cmd.append("--")
    cmd.extend(passthrough)

    env_overrides: Dict[str, str] = {
        ENV_PHYSICS_POOL_DIR: pool_dir,
        ENV_PROJECTIONS_DIR: proj_dir,
        ENV_CONFIGS_DIR: cfg_dir,
        ENV_PIPETWIN_POOL_DIR: pool_dir,
        ENV_PIPETWIN_PROJ_DIR: proj_dir,
    }
    if args.default_view:
        env_overrides[ENV_DEFAULT_VIEW] = str(args.default_view)
        env_overrides[ENV_PIPETWIN_DEFAULT_VIEW] = str(args.default_view)

    return cmd, env_overrides


def parse_app_context(
    argv: Optional[Sequence[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Optional[str]]:
    """Resolve studio directory paths inside `eda_studio/app.py`.

    CLI passthrough flags take precedence over `PIPEPOOL_*` and `PIPETWIN_*`
    environment variables, which in turn override repository-relative defaults.
    """
    env = environ if environ is not None else os.environ
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--physics-pool-dir",
        type=str,
        default=_resolve_env_value(
            env, ENV_PHYSICS_POOL_DIR, ENV_PIPETWIN_POOL_DIR, "data/physics_pool"
        ),
    )
    parser.add_argument(
        "--projections-dir",
        type=str,
        default=_resolve_env_value(
            env, ENV_PROJECTIONS_DIR, ENV_PIPETWIN_PROJ_DIR, "data/projections"
        ),
    )
    parser.add_argument(
        "--configs-dir",
        type=str,
        default=_resolve_env_value(env, ENV_CONFIGS_DIR, None, "configs"),
    )
    parser.add_argument(
        "--default-view",
        type=str,
        default=_resolve_env_value(env, ENV_DEFAULT_VIEW, ENV_PIPETWIN_DEFAULT_VIEW, None),
    )
    ns, _ = parser.parse_known_args(list(argv) if argv is not None else sys.argv[1:])
    return {
        "physics_pool_dir": str(ns.physics_pool_dir),
        "projections_dir": str(ns.projections_dir),
        "configs_dir": str(ns.configs_dir),
        "default_view": str(ns.default_view) if ns.default_view else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for `pipepool-studio` and `python -m eda_studio.cli`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    app_path = default_app_path()
    cmd, env_overrides = build_streamlit_command(args, app_path=app_path)

    if not app_path.is_file():
        print(
            f"[ERROR] Streamlit workbench entrypoint not found: {app_path}",
            file=sys.stderr,
        )
        return 2

    if Path(cmd[0]).resolve(strict=False) != Path(sys.executable).resolve(strict=False):
        print(
            f"[{__title__}] Using repository venv interpreter: {cmd[0]} "
            f"(invoked via {sys.executable})",
            file=sys.stderr,
        )

    env = dict(os.environ)
    env.update(env_overrides)

    proc = subprocess.run(cmd, env=env, shell=False, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

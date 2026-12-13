"""PipeTwin-450 Visual EDA & Model Benchmark Studio — multipage entrypoint.

Launch via ``pipepool-studio`` or ``./venv/bin/python -m eda_studio.cli``.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
from typing import List

_STUDIO_DIR = Path(__file__).resolve().parent
_REPO_ROOT = str(_STUDIO_DIR.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pyarrow as pa
import streamlit as st

from eda_studio.cli import parse_app_context


def _check_runtime_compatibility() -> List[str]:
    """Return runtime compatibility issues when launched outside the repository venv."""
    issues: List[str] = []
    missing_st: List[str] = []
    if not hasattr(st, "grid"):
        missing_st.append("st.grid")
    if not hasattr(st, "menu_button"):
        missing_st.append("st.menu_button")
    try:
        if "on_change" not in inspect.signature(st.tabs).parameters:
            missing_st.append("st.tabs(on_change=...)")
    except (TypeError, ValueError):
        pass
    if missing_st:
        issues.append(
            f"Streamlit {st.__version__} is missing required APIs ({', '.join(missing_st)}); "
            "requires streamlit>=1.68.0."
        )

    try:
        pa_major = int(str(pa.__version__).split(".", 1)[0])
    except ValueError:
        pa_major = 0
    if pa_major and pa_major < 20:
        issues.append(
            f"PyArrow {pa.__version__} cannot read Parquet size-statistics histograms written by "
            "PyArrow 25.x (OSError: Repetition level histogram size mismatch); requires pyarrow>=20.0.0."
        )
    return issues


def _render_runtime_incompatibility(issues: List[str]) -> None:
    """Render a legacy-Streamlit-safe error banner with exact venv launch instructions."""
    st.title("PipeTwin-450 studio runtime error", anchor=False)
    bullets = "\n".join(f"- {item}" for item in issues)
    body = (
        f"Active interpreter: `{sys.executable}` "
        f"(Python {sys.version.split()[0]}, Streamlit {st.__version__}, PyArrow {pa.__version__}).\n\n"
        f"{bullets}\n\n"
        "Launch EDA Studio with the repository virtual environment instead:"
    )
    try:
        has_title = "title" in inspect.signature(st.error).parameters
    except (TypeError, ValueError):
        has_title = False
    if has_title:
        st.error(body, title="Incompatible Python environment for EDA Studio", icon=":material/error:")
    else:
        st.error(f"Incompatible Python environment for EDA Studio\n\n{body}")
    st.code(
        "./venv/bin/python -m eda_studio.cli \\\n"
        "    --physics-pool-dir data/physics_pool_prod \\\n"
        "    --projections-dir data/projections_prod \\\n"
        "    --default-view pool-v4.1-prod-8k",
        language="bash",
    )


def main() -> None:
    st.set_page_config(
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    compat_issues = _check_runtime_compatibility()
    if compat_issues:
        _render_runtime_incompatibility(compat_issues)
        return

    st.session_state["_studio_cli_context"] = parse_app_context()

    pages = [
        st.Page(
            str(_STUDIO_DIR / "app_pages" / "dataset_explorer.py"),
            title="Dataset explorer",
            icon=":material/dataset:",
            url_path="dataset_explorer",
            default=True,
            help=(
                "Explore Phase-1 physics trajectories, mass-conservation QA gates, "
                "sampling distributions, and Phase-2 forecast windows."
            ),
        ),
        st.Page(
            str(_STUDIO_DIR / "app_pages" / "model_benchmarks.py"),
            title="Model benchmarks & diagnostics",
            icon=":material/monitoring:",
            url_path="model_benchmarks",
            help=(
                "Compare trained neural surrogates across multi-event forecasts, "
                "near-t0 whip diagnostics, online calibration, FDI CUSUM, and exports."
            ),
        ),
        st.Page(
            str(_STUDIO_DIR / "app_pages" / "online_deployment.py"),
            title="Online deployment simulation",
            icon=":material/sensors:",
            url_path="online_deployment",
            help=(
                "Explore the 371h Raw SCADA field trace and simulate causal online "
                "deployment across IUKF calibration, Oracle θ*, custom what-if θ, "
                "and 1-D FVM PDE mass conservation."
            ),
        ),
    ]
    nav = st.navigation(pages, position="top")
    nav.run()


if __name__ == "__main__":
    main()

"""Headless Streamlit `AppTest` verification suite for the full-width academic dashboard (E-06).

Strictly uses ``streamlit.testing.v1.AppTest`` (zero Selenium/Playwright).
Verifies:
- E-06 ``test_streamlit_apptest_all_six_tabs_zero_exceptions`` against real ``pool-v4.1-pilot``
- ZERO ``st.sidebar`` elements anywhere in the app
- All 4 redesigned views (Mass conservation, Sampling distributions, Trajectory & parameters,
  Forecast windows), top control bar filters, extreme-case quick jumps, spatial time slider,
  Hovmöller field selector, and modal rank slider with ``len(at.exception) == 0``
- Strict ``< 200 LOC`` modular budget for every view renderer, zero ``use_container_width``,
  zero ``unsafe_allow_html``, explicit ``alt=`` on charts/tables/dataframes, valid academic
  ``.streamlit/config.toml``, bounded cache caps (8 / 32 / 16), and zero writes to
  ``configs/simulation_config.json``.
"""

from __future__ import annotations

import ast
from pathlib import Path
import tomllib

import pytest
from streamlit.testing.v1 import AppTest

from eda_studio.cli import ENV_DEFAULT_VIEW
from eda_studio.io_layer import (
    CACHE_MAX_MANIFESTS,
    CACHE_MAX_TRAJECTORIES,
    CACHE_MAX_WINDOW_SLICES,
    DEFAULT_CONFIGS_DIR,
    REPO_ROOT,
    clear_all_caches,
    compute_file_sha256,
)

APP_PATH = REPO_ROOT / "eda_studio" / "app.py"
PAGES_DIR = REPO_ROOT / "eda_studio" / "pages_impl"
THEME_CONFIG_PATH = REPO_ROOT / ".streamlit" / "config.toml"

EXPECTED_TAB_LABELS = [
    ":material/balance: Mass conservation",
    ":material/bar_chart: Sampling distributions",
    ":material/timeline: Trajectory & parameters (240 h)",
    ":material/view_timeline: Forecast windows",
]


def _snapshot_config_digests() -> dict[str, str]:
    return {
        p.name: compute_file_sha256(p)
        for p in sorted(DEFAULT_CONFIGS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}
    }


def _find_by_key(elements, key: str):
    for elem in elements:
        if getattr(elem, "key", None) == key:
            return elem
    raise KeyError(f"Widget with key={key!r} not found in {[getattr(e, 'key', None) for e in elements]}")


# ---------------------------------------------------------------------------
# Mandatory Acceptance Test E-06: Headless AppTest Across All Redesigned Views
# ---------------------------------------------------------------------------


def test_streamlit_apptest_all_six_tabs_zero_exceptions() -> None:
    """E-06: Exercise full-width zero-sidebar academic dashboard across all 4 views with 0 exceptions."""
    clear_all_caches()
    before_digests = _snapshot_config_digests()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    # 1. Cold boot: zero exceptions, zero sidebar elements, 4 clean academic views & 5 KPI cards
    assert len(at.exception) == 0, f"Unexpected exceptions on startup: {[str(e) for e in at.exception]}"
    assert len(at.sidebar) == 0, "Dashboard must not render any st.sidebar elements"
    assert [t.label for t in at.tabs] == EXPECTED_TAB_LABELS
    assert at.session_state["ctrl_view_id"] == "pool-v4.1-pilot"
    assert len(at.metric) >= 5

    # 2. View 1 (Mass conservation): verify charts + table, switch grouping, error metric, x-axis & QA expander
    assert len(at.get("plotly_chart")) == 2
    assert len(at.dataframe) >= 1
    _find_by_key(at.segmented_control, "v1_group_by").set_value("split").run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "v1_error_metric").set_value("eps_breath").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "v1_x_col").select("p_anchor_bar").run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "v1_color_by").set_value("split").run()
    assert len(at.exception) == 0
    at.session_state["v1_qa_expander"] = True
    at.run()
    assert len(at.exception) == 0
    assert len(at.dataframe) >= 2

    # 3. Top Control Bar: split & event-family filters, readable scenario switching & extreme-case menu
    _find_by_key(at.selectbox, "ctrl_split").select("train").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "ctrl_family").select("step_change").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "ctrl_split").select("in_distribution").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "ctrl_split").select("all").run()
    _find_by_key(at.selectbox, "ctrl_family").select("all").run()
    assert len(at.exception) == 0

    scen_box = _find_by_key(at.selectbox, "ctrl_scenario_id")
    assert len(scen_box.options) >= 10
    target_label = scen_box.options[min(5, len(scen_box.options) - 1)]
    assert " — " in target_label, f"Expected human-readable scenario label, got {target_label!r}"
    scen_box.select(target_label).run()
    assert len(at.exception) == 0
    assert at.session_state["active_scenario_id"].endswith(target_label.split(" — ", 1)[0])

    menu = _find_by_key(at.get("menu_button"), "ctrl_extreme_cases")
    assert len(menu.options) == 3
    for idx in range(len(menu.options)):
        menu = _find_by_key(at.get("menu_button"), "ctrl_extreme_cases")
        menu.click_index(idx).run()
        assert len(at.exception) == 0, f"Exception after extreme-case jump idx={idx}: {at.exception}"
        assert at.session_state["ctrl_split"] == "all"
        assert at.session_state["ctrl_family"] == "all"

    # 4. View 2 (Sampling distributions): switch view, verify 3 charts + stats table, toggle OOD & axes
    at.session_state["main_tabs"] = EXPECTED_TAB_LABELS[1]
    at.run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert len(at.get("plotly_chart")) == 3
    assert len(at.dataframe) >= 1
    _find_by_key(at.toggle, "v2_exclude_ood").set_value(True).run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "v2_dist_color").set_value("event_family").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "v2_x_col").select("m_ss_kg_s").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "v2_y_col").select("p_out_steady_bar").run()
    assert len(at.exception) == 0
    _find_by_key(at.selectbox, "v2_scatter_color").select("event_family").run()
    assert len(at.exception) == 0

    # 5. View 3 (Trajectory & parameters 240 h): verify 3 param tables + 3 charts, spatial slider & Hovmöller
    at.session_state["main_tabs"] = EXPECTED_TAB_LABELS[2]
    at.run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert len(at.table) == 3
    assert len(at.get("plotly_chart")) == 3
    _find_by_key(at.slider, "v3_spatial_time_h").set_value(60.0).run()
    assert len(at.exception) == 0
    _find_by_key(at.toggle, "v3_show_residual_inset").set_value(False).run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "v3_hovmoller_field").set_value("flow_deviation").run()
    assert len(at.exception) == 0
    _find_by_key(at.segmented_control, "v3_hovmoller_field").set_value("temperature").run()
    assert len(at.exception) == 0

    # 6. View 4 (Forecast windows): verify core 2 charts + metrics, window origin switch, lead & M_keep sliders
    at.session_state["main_tabs"] = EXPECTED_TAB_LABELS[3]
    at.run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    v4_chart_keys = {str(c.key) for c in at.get("plotly_chart")}
    assert {"v4_causal_split", "v4_modal_trunc"}.issubset(v4_chart_keys)
    assert len(at.get("plotly_chart")) >= 2
    v4_t0 = _find_by_key(at.selectbox, "v4_window_t0")
    if len(v4_t0.options) > 1:
        v4_t0.select_index(1).run()
        assert len(at.exception) == 0
    _find_by_key(at.slider, "v4_lead_tau").set_value(48).run()
    assert len(at.exception) == 0
    _find_by_key(at.slider, "v4_m_keep").set_value(16).run()
    assert len(at.exception) == 0

    # 7. Cache refresh button in top control bar
    _find_by_key(at.button, "ctrl_refresh_cache").click().run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0

    # 8. Confirm ZERO real config files (including simulation_config.json) were modified on disk
    assert _snapshot_config_digests() == before_digests


# ---------------------------------------------------------------------------
# Architectural, Theme & Accessibility Verification Guards
# ---------------------------------------------------------------------------


def test_academic_ui_constraints_no_sidebar_no_deprecated_apis_and_under_200_loc() -> None:
    """Verify <200 LOC views, zero st.sidebar, zero use_container_width/unsafe_allow_html, alt= coverage, and valid TOML."""
    view_files = sorted(PAGES_DIR.glob("view_*.py"))
    assert len(view_files) == 8
    model_ctx_path = PAGES_DIR / "model_context.py"
    for vf in [*view_files, model_ctx_path]:
        n_lines = len(vf.read_text(encoding="utf-8").splitlines())
        assert n_lines < 200, f"{vf.name} has {n_lines} LOC (must be strictly < 200 LOC)"

    app_pages = sorted((REPO_ROOT / "eda_studio" / "app_pages").glob("*.py"))
    ui_sources = [APP_PATH, PAGES_DIR / "__init__.py", model_ctx_path, *app_pages, *view_files]
    for src_path in ui_sources:
        text = src_path.read_text(encoding="utf-8")
        assert "use_container_width" not in text, f"Deprecated use_container_width found in {src_path.name}"
        assert "unsafe_allow_html" not in text, f"unsafe_allow_html found in {src_path.name}"

        tree = ast.parse(text, filename=str(src_path))
        for node in ast.walk(tree):
            # Zero selenium/playwright imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("selenium", "playwright"))
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("selenium", "playwright"))
            # Zero st.sidebar attribute access
            if isinstance(node, ast.Attribute) and node.attr == "sidebar":
                raise AssertionError(f"Forbidden st.sidebar reference in {src_path.name}:{node.lineno}")
            # Accessible alt= required on every plotly_chart, dataframe, table, and image call
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"plotly_chart", "dataframe", "table", "image"}:
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "alt" in kw_names, f"Missing alt= on st.{node.func.attr} in {src_path.name}:{node.lineno}"

    # Verify academic .streamlit/config.toml
    assert THEME_CONFIG_PATH.is_file(), ".streamlit/config.toml must exist"
    cfg = tomllib.loads(THEME_CONFIG_PATH.read_text(encoding="utf-8"))
    theme = cfg.get("theme", {})
    assert theme.get("base") == "light"
    assert theme.get("backgroundColor", "").upper() == "#FFFFFF"
    assert theme.get("primaryColor", "").upper() == "#1B365D"
    assert "paddingTop" in theme
    assert "enableAgentApi" not in str(cfg)


def test_env_context_override_and_bounded_cache_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PIPEPOOL_DEFAULT_VIEW env override, §2.3 bounded cache capacities (8/32/16) & immutable configs."""
    before_digests = _snapshot_config_digests()
    monkeypatch.setenv(ENV_DEFAULT_VIEW, "pool-v4.1-pilot")
    clear_all_caches()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert len(at.sidebar) == 0
    assert at.session_state["ctrl_view_id"] == "pool-v4.1-pilot"

    assert (CACHE_MAX_MANIFESTS, CACHE_MAX_TRAJECTORIES, CACHE_MAX_WINDOW_SLICES) == (8, 32, 16)
    init_src = (PAGES_DIR / "__init__.py").read_text(encoding="utf-8")
    assert "max_entries=CACHE_MAX_MANIFESTS" in init_src
    assert "max_entries=CACHE_MAX_TRAJECTORIES" in init_src
    assert "max_entries=CACHE_MAX_WINDOW_SLICES" in init_src

    assert _snapshot_config_digests() == before_digests


def test_manifest_oserror_renders_clean_error_alert() -> None:
    """Verify Parquet OSError during manifest load surfaces an on-page st.error instead of crashing."""
    from unittest.mock import patch

    clear_all_caches()
    with patch(
        "eda_studio.pages_impl.load_view_manifests",
        side_effect=OSError("Repetition level histogram size mismatch while reading manifest.parquet"),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()

    assert len(at.exception) == 0, f"Expected clean st.error, got uncaught exception: {at.exception}"
    assert len(at.error) >= 1
    assert "Repetition level histogram size mismatch" in at.error[0].value
    clear_all_caches()

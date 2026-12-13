"""Unit, visual-invariant, and headless AppTest suite for EDA Studio Page 3.

Covers:
1. Static, governance & accessibility invariants across ``online_deployment_io.py``,
   ``online_deployment_plots.py``, ``app_pages/online_deployment.py``, and ``app.py``:
   - Zero post-processing / batch export pipelines
   - Zero ``use_container_width``, zero ``unsafe_allow_html``, zero ``st.sidebar``
   - Keyword-only ``alt=`` on every ``st.plotly_chart``, ``st.dataframe``, ``st.table``
   - Real labels on all input widgets (icon-only buttons use Material icon ids)
   - Gate R-1 zero-leak anonymization compliance (neutral ``Inlet`` / ``Outlet``)
   - Immutability of ``configs/simulation_config.json``
2. Cached data I/O & causal simulation engine (``eda_studio/online_deployment_io.py``):
   - Raw SCADA SI / bar-abs loading & 3 JSON benchmark bundle assembly
   - Graceful degradation on missing CSV / JSON / checkpoint artifacts
   - Frozen CPU surrogate runtime loading & live PyTorch causal rollouts
   - Exact barotropic continuity residual & cumulative mass conservation metrics
3. Pure-Plotly visualization invariants (``eda_studio/online_deployment_plots.py``):
   - Zero bar traces / stepped histograms (100% ``scatter`` traces)
   - Strictly zero green colors anywhere in serialized Plotly JSON
   - Royal Cobalt (``#005BBB``) / Crimson (``#CC3311``) / Black (``#000000``) palette
   - Solid = ``M6_iukf`` / PDE, Dashed = ``Oracle θ*``
   - Actual matched-horizon 1-D FVM PDE errors (never a flat constant line)
   - Lifted ``y=0`` lower margin + square PDE markers in mass conservation charts
4. Headless ``streamlit.testing.v1.AppTest`` multipage navigation & full interactive
   verification across all 4 tabs and controls on ``app_pages/online_deployment.py``.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Any, List, Tuple

import numpy as np
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from eda_studio.io_layer import REPO_ROOT, compute_file_sha256
from eda_studio.online_deployment_io import (
    BARG_TO_BAR_ABS_OFFSET,
    CELSIUS_TO_KELVIN_OFFSET,
    COLD_PRIOR_THETA,
    DEPLOYMENT_MILESTONES,
    OFFLINE_PDE_THETA_REF,
    SETTLED_GATE_H,
    SUPPORTED_ARCHS,
    OnlineDeploymentBundlePack,
    SurrogateRuntimePack,
    build_kpi_summary,
    build_settled_summary_table,
    get_active_theta_at,
    get_deployment_snapshot,
    load_online_deployment_bundles,
    load_surrogate_runtime,
    normalize_arch_name,
    normalize_regime_name,
    run_live_causal_rollout,
)
from eda_studio.online_deployment_plots import (
    COLOR_GATE,
    COLOR_PDE,
    COLOR_PI_GRU,
    COLOR_PI_LSTM,
    COLOR_SCADA,
    build_horizon_rmse_mape_alt_text,
    build_horizon_rmse_mape_figure,
    build_mass_conservation_alt_text,
    build_mass_conservation_figure,
    build_param_convergence_alt_text,
    build_param_convergence_and_linepack_mape_figure,
    build_parity_grid_alt_text,
    build_parity_grid_figure,
    build_residual_kde_and_deployment_mape_alt_text,
    build_residual_kde_and_deployment_mape_figure,
    build_telemetry_alt_text,
    build_telemetry_and_live_sim_figure,
)
from scripts.verify_release import LEAK_PATTERNS

APP_PATH = REPO_ROOT / "eda_studio" / "app.py"
PAGE_PATH = REPO_ROOT / "eda_studio" / "app_pages" / "online_deployment.py"
IO_PATH = REPO_ROOT / "eda_studio" / "online_deployment_io.py"
PLOTS_PATH = REPO_ROOT / "eda_studio" / "online_deployment_plots.py"
SIM_CONFIG_PATH = REPO_ROOT / "configs" / "simulation_config.json"

PAGE3_FILES: Tuple[Path, ...] = (IO_PATH, PLOTS_PATH, PAGE_PATH, APP_PATH)

HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6})\b")
RGB_COLOR_RE = re.compile(
    r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*[0-9.]+)?\s*\)",
    re.IGNORECASE,
)


def _is_green_rgb(r: int, g: int, b: int) -> bool:
    """Return True if an RGB color is perceptually green/teal/emerald."""
    return g > r + 15 and g > b + 15


def _find_green_colors(text: str) -> List[str]:
    found: List[str] = []
    for m in HEX_COLOR_RE.finditer(text):
        hx = m.group(1)
        r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        if _is_green_rgb(r, g, b):
            found.append(f"#{hx}")
    for m in RGB_COLOR_RE.finditer(text):
        r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if _is_green_rgb(r, g, b):
            found.append(m.group(0))
    return sorted(set(found))


def _assert_figure_invariants(fig: go.Figure, *, expect_non_empty: bool = True) -> None:
    """Assert pure scatter curves (zero bar/histogram), zero green colors, and valid traces."""
    assert isinstance(fig, go.Figure)
    if expect_non_empty:
        assert len(fig.data) > 0, "Expected non-empty Plotly traces"

    for tr in fig.data:
        tr_type = getattr(tr, "type", "")
        assert tr_type not in {"bar", "histogram", "histogram2d", "histogram2dcontour"}, (
            f"Forbidden bar/histogram trace type {tr_type!r} on trace {getattr(tr, 'name', '')!r}"
        )
        assert tr_type == "scatter", f"Expected pure curve scatter trace, got {tr_type!r}"

    fig_json = fig.to_json()
    greens = _find_green_colors(fig_json)
    assert not greens, f"Forbidden green color(s) found in Plotly JSON: {greens}"


def _find_by_key(elements: Any, key: str) -> Any:
    for elem in elements:
        if getattr(elem, "key", None) == key:
            return elem
    raise KeyError(
        f"Widget with key={key!r} not found in {[getattr(e, 'key', None) for e in elements]}"
    )


# ---------------------------------------------------------------------------
# 1. Static, Governance, Zero-Leak & Accessibility Invariants
# ---------------------------------------------------------------------------


def test_static_governance_zero_export_zero_deprecated_and_zero_leak() -> None:
    """Verify zero post-processing/export, zero deprecated APIs, a11y alt=, and Gate R-1 zero-leak."""
    for path in PAGE3_FILES:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src, f"use_container_width in {path.name}"
        assert "unsafe_allow_html" not in src, f"unsafe_allow_html in {path.name}"

        # Gate R-1 zero-leak compliance
        for category, rule_name, pattern in LEAK_PATTERNS:
            match = pattern.search(src)
            assert match is None, (
                f"Gate R-1 violation ({category}/{rule_name}) in {path.name}: {match.group(0)!r}"
            )

        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "sidebar":
                raise AssertionError(f"Forbidden st.sidebar in {path.name}:{node.lineno}")

    # Confirm ZERO post-processing / batch export pipeline in Page 3 modules
    forbidden_export_tokens = (
        "download_button",
        "write_image",
        "savefig",
        "export_report",
        "export_bundle",
        "post_process",
    )
    for path in (IO_PATH, PLOTS_PATH, PAGE_PATH):
        src = path.read_text(encoding="utf-8")
        for tok in forbidden_export_tokens:
            assert tok not in src, f"Forbidden export/post-processing token {tok!r} in {path.name}"

    # Plots module must remain pure Plotly with zero Streamlit dependency and zero green hex codes
    plots_src = PLOTS_PATH.read_text(encoding="utf-8")
    assert _find_green_colors(plots_src) == [], f"Green hex found in {PLOTS_PATH.name}"
    plots_tree = ast.parse(plots_src, filename=str(PLOTS_PATH))
    for node in ast.walk(plots_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("streamlit")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("streamlit")

    # Page 3 accessibility checks: alt= on all charts/dataframes/tables, real labels on inputs
    page_src = PAGE_PATH.read_text(encoding="utf-8")
    page_tree = ast.parse(page_src, filename=str(PAGE_PATH))
    chart_count = 0
    df_count = 0
    input_widgets = {
        "slider",
        "selectbox",
        "segmented_control",
        "pills",
        "toggle",
        "text_input",
        "number_input",
        "checkbox",
        "radio",
        "multiselect",
    }
    for node in ast.walk(page_tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        attr = node.func.attr
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}

        if attr in {"plotly_chart", "dataframe", "table", "image"}:
            assert "alt" in kw_map, f"Missing alt= on st.{attr} at {PAGE_PATH.name}:{node.lineno}"
            if isinstance(kw_map["alt"], ast.Constant):
                assert str(kw_map["alt"].value).strip(), f"Empty alt= at {PAGE_PATH.name}:{node.lineno}"
            if attr == "plotly_chart":
                chart_count += 1
            elif attr == "dataframe":
                df_count += 1

        if attr in input_widgets:
            label_node = node.args[0] if node.args else kw_map.get("label")
            assert label_node is not None, f"Missing label on {attr} at {PAGE_PATH.name}:{node.lineno}"
            if isinstance(label_node, ast.Constant):
                assert str(label_node.value).strip(), (
                    f"Empty label on input widget {attr} at {PAGE_PATH.name}:{node.lineno}"
                )

        if attr == "button":
            label_node = node.args[0] if node.args else kw_map.get("label")
            if isinstance(label_node, ast.Constant) and str(label_node.value) == "":
                assert "icon" in kw_map, (
                    f"Icon-only button missing icon= at {PAGE_PATH.name}:{node.lineno}"
                )

    assert chart_count == 6, f"Expected 6 st.plotly_chart calls on Page 3, found {chart_count}"
    assert df_count == 5, f"Expected 5 st.dataframe calls on Page 3, found {df_count}"


# ---------------------------------------------------------------------------
# 2. Data I/O, Causal Snapshot & Live PyTorch Rollout Tests
# ---------------------------------------------------------------------------


def test_load_online_deployment_bundles_and_conversions() -> None:
    """Verify 371h Raw SCADA SI/bar-abs conversion, PDE alignment, and 3 JSON bundles."""
    pack = load_online_deployment_bundles()
    assert pack.is_ready
    assert pack.n_rows == 371
    assert pack.has_parity_bundle
    assert pack.has_timeseries_bundle
    assert pack.has_mass_cons_bundle
    assert not pack.missing_artifacts
    assert set(pack.available_archs) == {"PI-GRU", "PI-LSTM"}

    df = pack.scada_df
    assert int(df["t_h"].iloc[0]) == 0
    assert int(df["t_h"].iloc[-1]) == 370
    np.testing.assert_allclose(
        df["p_in_bar"].to_numpy(),
        df["p_in_barg"].to_numpy() + BARG_TO_BAR_ABS_OFFSET,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        df["t_in_k"].to_numpy(),
        df["t_in_c"].to_numpy() + CELSIUS_TO_KELVIN_OFFSET,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        df["dp_bar"].to_numpy(),
        df["p_in_bar"].to_numpy() - df["p_out_bar"].to_numpy(),
        atol=1e-9,
    )
    assert np.all(np.isfinite(df["p_in_pde_bar"].to_numpy()))
    assert np.all(np.isfinite(df["lp_pde_t"].to_numpy()))

    assert pack.pde_reference["alpha_eps"] == pytest.approx(OFFLINE_PDE_THETA_REF[0], rel=1e-5)
    assert pack.pde_reference["k_c"] == pytest.approx(OFFLINE_PDE_THETA_REF[1], rel=1e-5)
    assert pack.pde_reference["eps_drift_kg_s"] == pytest.approx(OFFLINE_PDE_THETA_REF[2], rel=1e-5)

    summary_df = build_settled_summary_table(pack)
    assert len(summary_df) == 5
    assert list(summary_df["Model"])[0] == "1-D FVM PDE"

    kpi = build_kpi_summary(pack, archs=SUPPORTED_ARCHS)
    assert kpi["lead_1h_m6"]["rmse_bar"] is not None and kpi["lead_1h_m6"]["rmse_bar"] < 0.25
    assert kpi["roll_168h_oracle"]["mape_pct"] is not None
    assert kpi["mass_conservation"]["pde_hourly_rms_th"] == pytest.approx(0.015, abs=0.01)


def test_missing_artifacts_graceful_fallback(tmp_path: Path) -> None:
    """Missing CSV, JSON bundles, or checkpoints must degrade gracefully without crashing."""
    missing_pack = load_online_deployment_bundles(
        scada_csv_path=tmp_path / "absent.csv",
        bench_dir=tmp_path / "absent_bench",
    )
    assert not missing_pack.is_ready
    assert not missing_pack.has_parity_bundle
    assert not missing_pack.has_timeseries_bundle
    assert not missing_pack.has_mass_cons_bundle
    assert len(missing_pack.missing_artifacts) == 4

    snap_missing = get_deployment_snapshot(missing_pack, t0_h=60, horizon_h=24)
    assert snap_missing.effective_horizon_h == 0
    assert snap_missing.history_df.empty

    missing_rt = load_surrogate_runtime(
        gru_ckpt_path=tmp_path / "no_gru.pt",
        lstm_ckpt_path=tmp_path / "no_lstm.pt",
        scada_proj_dir=tmp_path / "no_proj",
        pvt_path=tmp_path / "no_pvt.npz",
    )
    assert not missing_rt.ready
    assert missing_rt.available_archs == ()
    assert len(missing_rt.errors) >= 1

    real_pack = load_online_deployment_bundles()
    res_err = run_live_causal_rollout(
        "PI-GRU",
        t0_h=168,
        horizon_h=24,
        bundle_pack=real_pack,
        runtime_pack=missing_rt,
        use_cache=False,
    )
    assert not res_err.ok
    assert res_err.error


def test_aliases_theta_lookup_and_causal_snapshots() -> None:
    """Verify arch/regime aliases, causal parameter lookup, and snapshot window slicing."""
    assert normalize_arch_name("pi_gru") == "PI-GRU"
    assert normalize_arch_name("pi-lstm") == "PI-LSTM"
    assert normalize_regime_name("Oracle θ*") == "oracle"
    assert normalize_regime_name("Custom θ what-if") == "custom"
    assert normalize_regime_name("Online M6_iukf") == "M6_iukf"

    pack = load_online_deployment_bundles()
    rt = load_surrogate_runtime()
    assert rt.ready
    assert set(rt.available_archs) == {"PI-GRU", "PI-LSTM"}

    # Cold start vs settled vs oracle vs custom parameter lookups
    th_cold = get_active_theta_at(pack, "PI-GRU", 12, regime="M6_iukf")
    th_set = get_active_theta_at(pack, "PI-GRU", 168, regime="M6_iukf")
    th_or = get_active_theta_at(pack, "PI-GRU", 168, regime="oracle")
    th_cus = get_active_theta_at(
        pack, "PI-GRU", 168, regime="custom", theta_override=(1.05, 0.94, 1.20)
    )
    assert th_cold["last_update_t_h"] <= 12
    assert th_set["norm_theta_err"] < th_cold["norm_theta_err"]
    assert th_or["norm_theta_err"] == pytest.approx(0.0)
    assert th_cus["alpha_eps"] == pytest.approx(1.05)
    assert th_cus["k_c"] == pytest.approx(0.94)
    assert th_cus["eps_drift_kg_s"] == pytest.approx(1.20)

    # Snapshot at t0=168h, horizon=24h
    snap = get_deployment_snapshot(
        pack,
        t0_h=168,
        horizon_h=24,
        archs=("PI-GRU", "PI-LSTM"),
        regime="M6_iukf",
        include_live_forecast=True,
        runtime_pack=rt,
    )
    assert snap.t0_h == 168
    assert snap.is_settled is True
    assert snap.effective_horizon_h == 24
    assert snap.lookback_range_h == (156, 168)
    assert snap.forecast_range_h == (169, 192)
    assert len(snap.history_df) == 169
    assert len(snap.lookback_df) == 13
    assert len(snap.forecast_df) == 24
    assert "p_in_pi_gru_bar" in snap.forecast_df.columns
    assert "p_in_pi_lstm_bar" in snap.forecast_df.columns
    assert snap.live_rollouts["PI-GRU"].ok
    assert snap.live_rollouts["PI-LSTM"].ok

    # End-of-trace boundary safety (t0=370h -> eff_h=0)
    snap_end = get_deployment_snapshot(
        pack, t0_h=370, horizon_h=168, archs=("PI-GRU",), regime="M6_iukf", runtime_pack=rt
    )
    assert snap_end.effective_horizon_h == 0
    assert snap_end.forecast_df.empty


def test_live_causal_rollouts_and_barotropic_mass_conservation() -> None:
    """Verify real CPU PyTorch rollouts across M6_iukf, Oracle, and Custom θ what-if."""
    pack = load_online_deployment_bundles()
    rt = load_surrogate_runtime()
    assert rt.ready

    for arch in ("PI-GRU", "PI-LSTM"):
        res_m6 = run_live_causal_rollout(
            arch, t0_h=168, horizon_h=168, regime="M6_iukf", bundle_pack=pack, runtime_pack=rt
        )
        assert res_m6.ok, f"Live rollout failed for {arch}: {res_m6.error}"
        assert res_m6.effective_horizon_h == 168
        assert res_m6.p_in_pred_bar.shape == (168,)
        assert res_m6.p_out_pred_bar.shape == (168,)
        assert res_m6.linepack_pred_t.shape == (168,)
        assert res_m6.r_mass_th.shape == (167,)
        assert res_m6.cum_mass_t.shape == (167,)
        assert np.all(np.isfinite(res_m6.p_in_pred_bar))
        assert np.all(np.isfinite(res_m6.r_mass_th))
        assert res_m6.metrics["rmse_bar"] < 1.5
        assert res_m6.metrics["mass_final_abs_cum_pct_inv"] < 1.0

    # Custom what-if perturbation must measurably change predictions
    res_or = run_live_causal_rollout(
        "PI-GRU", t0_h=168, horizon_h=24, regime="oracle", bundle_pack=pack, runtime_pack=rt
    )
    res_custom = run_live_causal_rollout(
        "PI-GRU",
        t0_h=168,
        horizon_h=24,
        theta_override=(1.35, 0.85, 0.10),
        bundle_pack=pack,
        runtime_pack=rt,
    )
    assert res_or.ok and res_custom.ok
    assert res_custom.regime == "custom"
    assert not np.allclose(res_or.p_in_pred_bar, res_custom.p_in_pred_bar, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. Pure-Plotly Visual & Scientific Contract Tests
# ---------------------------------------------------------------------------


def test_all_six_plot_builders_visual_and_scientific_invariants() -> None:
    """Verify zero bars, zero green, exact palette/linestyles, matched PDE, and lifted y=0."""
    # Palette contract constants
    assert COLOR_PDE == "#000000"
    assert COLOR_SCADA == "#000000"
    assert COLOR_PI_GRU == "#005BBB"
    assert COLOR_PI_LSTM == "#CC3311"
    assert COLOR_GATE == "#475569"

    pack = load_online_deployment_bundles()
    rt = load_surrogate_runtime()
    snap = get_deployment_snapshot(
        pack, t0_h=168, horizon_h=168, archs=("PI-GRU", "PI-LSTM"), regime="M6_iukf", runtime_pack=rt
    )

    # 1. Telemetry & live simulation figure
    fig_tel = build_telemetry_and_live_sim_figure(pack, snap)
    _assert_figure_invariants(fig_tel)
    fig_tel_zoom = build_telemetry_and_live_sim_figure(pack, snap, zoom_around_cursor=True)
    _assert_figure_invariants(fig_tel_zoom)
    alt_tel = build_telemetry_alt_text(snap)
    assert len(alt_tel) > 40 and "168" in alt_tel

    # 2. Settled horizon RMSE & MAPE figure (actual matched PDE, solid M6 vs dashed Oracle)
    fig_hm = build_horizon_rmse_mape_figure(pack, active_horizon_h=168)
    _assert_figure_invariants(fig_hm)
    trace_by_name = {tr.name: tr for tr in fig_hm.data if tr.showlegend}
    assert "1-D FVM PDE (Actual)" in trace_by_name
    assert "PI-GRU (M6_iukf)" in trace_by_name
    assert "PI-GRU (Oracle θ*)" in trace_by_name
    assert "PI-LSTM (M6_iukf)" in trace_by_name
    assert "PI-LSTM (Oracle θ*)" in trace_by_name

    # Actual matched PDE error curve must NOT be a flat constant line
    pde_y = np.asarray(trace_by_name["1-D FVM PDE (Actual)"].y, dtype=np.float64)
    assert float(np.ptp(pde_y)) > 1.0e-4, "PDE error trace must vary by matched horizon, not be flat"
    assert trace_by_name["1-D FVM PDE (Actual)"].line.color == COLOR_PDE
    assert trace_by_name["1-D FVM PDE (Actual)"].line.dash == "solid"
    assert trace_by_name["1-D FVM PDE (Actual)"].marker.symbol == "square"
    assert trace_by_name["PI-GRU (M6_iukf)"].line.color == COLOR_PI_GRU
    assert trace_by_name["PI-GRU (M6_iukf)"].line.dash == "solid"
    assert trace_by_name["PI-GRU (Oracle θ*)"].line.color == COLOR_PI_GRU
    assert trace_by_name["PI-GRU (Oracle θ*)"].line.dash == "dash"
    assert trace_by_name["PI-LSTM (M6_iukf)"].line.color == COLOR_PI_LSTM
    assert trace_by_name["PI-LSTM (M6_iukf)"].line.dash == "solid"
    assert trace_by_name["PI-LSTM (Oracle θ*)"].line.color == COLOR_PI_LSTM
    assert trace_by_name["PI-LSTM (Oracle θ*)"].line.dash == "dash"
    assert len(build_horizon_rmse_mape_alt_text(pack)) > 40

    # 3. Residual KDE & deployment-time 168h rolling MAPE
    for res_h in ("roll_168h", "lead_168h", "lead_24h", "lead_1h"):
        fig_kde = build_residual_kde_and_deployment_mape_figure(
            pack, residual_horizon=res_h, cursor_t0_h=168
        )
        _assert_figure_invariants(fig_kde)
    assert len(build_residual_kde_and_deployment_mape_alt_text(pack)) > 40

    # 4. 1:1 Parity grid
    fig_par = build_parity_grid_figure(pack, horizons=("1h", "24h", "168h"), include_pde=True, include_dp_panel=True)
    _assert_figure_invariants(fig_par)
    assert len(build_parity_grid_alt_text(pack)) > 40

    # 5. Parameter convergence & linepack MAPE
    fig_cal = build_param_convergence_and_linepack_mape_figure(
        pack,
        cursor_t0_h=168,
        custom_theta={"alpha_eps": 1.05, "k_c": 0.94, "eps_drift_kg_s": 1.20},
        show_uncertainty_bands=True,
    )
    _assert_figure_invariants(fig_cal)
    assert len(build_param_convergence_alt_text(pack)) > 40

    # 6. Barotropic mass conservation (lifted y=0 lower margin + square PDE markers + live overlay)
    fig_mc = build_mass_conservation_figure(pack, live_rollouts=snap.live_rollouts)
    _assert_figure_invariants(fig_mc)
    y1_range = fig_mc.layout.yaxis.range
    y3_range = fig_mc.layout.yaxis3.range
    assert y1_range is not None and float(y1_range[0]) < 0.0, (
        f"Expected lifted y=0 margin on hourly mass conservation panel, got {y1_range}"
    )
    assert y3_range is not None and float(y3_range[0]) < 0.0, (
        f"Expected lifted y=0 margin on cumulative mass conservation panel, got {y3_range}"
    )
    mc_pde_traces = [tr for tr in fig_mc.data if tr.name == "1-D FVM PDE (Actual)"]
    assert len(mc_pde_traces) == 2
    for tr in mc_pde_traces:
        assert tr.line.color == COLOR_PDE
        assert tr.marker.symbol == "square"
    assert len(build_mass_conservation_alt_text(pack, live_rollouts=snap.live_rollouts)) > 40

    # Empty-bundle graceful fallback produces zero-green valid figures
    empty_pack = OnlineDeploymentBundlePack(
        scada_df=pack.scada_df.iloc[0:0].copy(),
        parity_bundle={},
        timeseries_bundle={},
        mass_cons_bundle={},
        artifact_status={},
    )
    for fig_empty in (
        build_telemetry_and_live_sim_figure(empty_pack, get_deployment_snapshot(empty_pack, 60)),
        build_horizon_rmse_mape_figure(empty_pack),
        build_residual_kde_and_deployment_mape_figure(empty_pack),
        build_parity_grid_figure(empty_pack),
        build_param_convergence_and_linepack_mape_figure(empty_pack),
        build_mass_conservation_figure(empty_pack),
    ):
        _assert_figure_invariants(fig_empty, expect_non_empty=False)


# ---------------------------------------------------------------------------
# 4. Headless Streamlit AppTest Multipage Navigation & Full Page 3 Walkthrough
# ---------------------------------------------------------------------------


def test_apptest_multipage_navigation_and_online_deployment_all_tabs() -> None:
    """Exercise Page 3 via eda_studio/app.py entrypoint across all 4 tabs & controls."""
    before_sha = compute_file_sha256(SIM_CONFIG_PATH)

    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert len(at.exception) == 0, f"Entrypoint exception: {[str(e) for e in at.exception]}"

    # Navigate to Page 3 ("Online deployment simulation")
    at.switch_page("app_pages/online_deployment.py").run()
    assert len(at.exception) == 0, f"Page 3 initial load exception: {[str(e) for e in at.exception]}"
    assert len(at.sidebar) == 0, "Page 3 must not render st.sidebar elements"
    assert len(at.metric) >= 9  # 5 top KPIs + 4 cursor KPIs + 4 param KPIs

    expected_tabs = [
        ":material/sensors: Telemetry & live simulation",
        ":material/compare: Residuals, parity & horizons",
        ":material/tune: Calibration & linepack MAPE",
        ":material/balance: Mass conservation (PDE vs. surrogates)",
    ]
    assert [t.label for t in at.tabs] == expected_tabs

    # Tab 1 (Telemetry & live simulation) default open: 1 chart + 2 dataframes
    assert len(at.get("plotly_chart")) == 1
    assert len(at.dataframe) >= 2

    # Exercise Deployment Control Bar: horizon, milestone preset, slider, regime, custom form
    _find_by_key(at.segmented_control, "od_horizon_h").set_value(24).run()
    assert len(at.exception) == 0

    _find_by_key(at.pills, "od_milestone_pick").set_value("Settled gate (60h)").run()
    assert len(at.exception) == 0
    assert at.session_state["od_t0_h"] == SETTLED_GATE_H

    _find_by_key(at.slider, "od_t0_h").set_value(202).run()
    assert len(at.exception) == 0

    _find_by_key(at.segmented_control, "od_regime").set_value("oracle").run()
    assert len(at.exception) == 0

    _find_by_key(at.segmented_control, "od_regime").set_value("custom").run()
    assert len(at.exception) == 0
    _find_by_key(at.slider, "od_form_alpha_eps").set_value(1.05)
    _find_by_key(at.slider, "od_form_k_c").set_value(0.94)
    _find_by_key(at.slider, "od_form_eps_drift").set_value(1.20)
    at.form_submit_button[0].click().run()
    assert len(at.exception) == 0
    assert at.session_state["od_custom_theta"] == pytest.approx((1.05, 0.94, 1.20))

    _find_by_key(at.segmented_control, "od_regime").set_value("M6_iukf").run()
    assert len(at.exception) == 0

    # Switch telemetry preview slice inside Tab 1
    _find_by_key(at.segmented_control, "od_preview_slice").set_value("lookback").run()
    assert len(at.exception) == 0

    # Tab 2: Residuals, parity & horizons (3 charts + 1 dataframe)
    at.session_state["od_tabs"] = expected_tabs[1]
    at.run()
    assert len(at.exception) == 0, f"Tab 2 exception: {[str(e) for e in at.exception]}"
    assert len(at.get("plotly_chart")) == 3
    assert len(at.dataframe) >= 1
    _find_by_key(at.segmented_control, "od_t2_kde_horizon").set_value("lead_24h").run()
    assert len(at.exception) == 0
    _find_by_key(at.toggle, "od_t2_oracle").set_value(False).run()
    assert len(at.exception) == 0
    _find_by_key(at.toggle, "od_t2_oracle").set_value(True).run()
    assert len(at.exception) == 0

    # Tab 3: Calibration & linepack MAPE (1 chart + 1 dataframe)
    at.session_state["od_tabs"] = expected_tabs[2]
    at.run()
    assert len(at.exception) == 0, f"Tab 3 exception: {[str(e) for e in at.exception]}"
    assert len(at.get("plotly_chart")) == 1
    assert len(at.dataframe) >= 1
    _find_by_key(at.toggle, "od_t3_show_unc").set_value(True).run()
    assert len(at.exception) == 0

    # Tab 4: Mass conservation (1 chart + 1 dataframe + live overlay toggle)
    at.session_state["od_tabs"] = expected_tabs[3]
    at.run()
    assert len(at.exception) == 0, f"Tab 4 exception: {[str(e) for e in at.exception]}"
    assert len(at.get("plotly_chart")) == 1
    assert len(at.dataframe) >= 1
    _find_by_key(at.toggle, "od_t4_live_overlay").set_value(True).run()
    assert len(at.exception) == 0

    # Confirm configs/simulation_config.json remained completely untouched
    assert compute_file_sha256(SIM_CONFIG_PATH) == before_sha

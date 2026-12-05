"""Unit tests for the PipeTwin-450 v4.1 release verification suite (`scripts/verify_release.py`).

Author: Phd. PE. S. E. ZARITA

Verifies all four release gates (R-1, R-2, R-3, R-4) in isolated `tmp_path`
fixtures and synthetic git repositories without mutating the main workspace.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import subprocess
from types import SimpleNamespace
from typing import Dict, Optional

import joblib
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from scripts import verify_release as vr


# ==============================================================================
# Helper Builders for Synthetic Git Repos & Artifacts
# ==============================================================================


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )


def _init_git_repo(
    repo: Path,
    *,
    author_name: str = "Phd. PE. S. E. ZARITA",
    author_email: str = "author@pipetwin.org",
) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", author_name)
    _git(repo, "config", "user.email", author_email)


def _make_valid_notebook(
    code_source: str = "x = 1 + 1\nprint(x)\n",
    outputs: Optional[list] = None,
) -> Dict[str, object]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            {
                "id": "cell-1-md",
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# PipeTwin-450 Algerian Sahara Pipeline Study\n", "Author: Phd. PE. S. E. ZARITA\n"],
            },
            {
                "id": "cell-1-code",
                "cell_type": "code",
                "metadata": {},
                "execution_count": 1,
                "source": code_source,
                "outputs": outputs if outputs is not None else [],
            },
        ],
    }


def _create_clean_synthetic_repo(repo: Path) -> Path:
    """Build a minimal git repository that passes Gates R-1, R-3, and R-4 cleanly."""
    _init_git_repo(repo)

    (repo / "README.md").write_text(
        "# PipeTwin-450\n\n"
        "Author: Phd. PE. S. E. ZARITA\n\n"
        "Natural gas transmission pipeline digital twin in the Algerian Sahara.\n\n"
        "- [Architecture](docs/architecture.md)\n"
        "- [Spec Index](specs/README.md)\n"
        "- [Archive](archive/README.md)\n"
        "- [External](https://example.org/docs)\n",
        encoding="utf-8",
    )
    (repo / "AGENTS.md").write_text(
        "# AGENTS\n\nSee [README.md](README.md) and [docs/](docs/).\n",
        encoding="utf-8",
    )
    (repo / "LICENSE").write_text(
        "MIT License\nCopyright (c) 2026 Phd. PE. S. E. ZARITA\n",
        encoding="utf-8",
    )
    (repo / "docs").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "architecture.md").write_text(
        "# Architecture\n\nBack to [README](../README.md#pipetwin-450).\n"
        "Saharan thermal corridor in Algeria.\n",
        encoding="utf-8",
    )
    (repo / "specs").mkdir(parents=True, exist_ok=True)
    (repo / "specs" / "README.md").write_text(
        "# Specifications\n\nSee [Architecture](../docs/architecture.md).\n",
        encoding="utf-8",
    )
    (repo / "archive").mkdir(parents=True, exist_ok=True)
    (repo / "archive" / "README.md").write_text(
        "# Archive\n\nReturn to [README](../README.md).\n",
        encoding="utf-8",
    )
    (repo / "data").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "scada_transient_317h.csv").write_text(
        "TIME_H,INLET Q,INLET P,INLET T,OUTLET Q,OUTLET P,OUTLET T\n"
        "0.0,114.11,70.05,49.86,113.88,64.77,18.08\n"
        "1.0,114.90,70.05,50.30,113.84,64.77,17.65\n",
        encoding="utf-8",
    )
    (repo / "data" / "elevation_profile.csv").write_text(
        "x,z\n0.0,462.0\n450085.0,751.0\n",
        encoding="utf-8",
    )
    (repo / "notebooks").mkdir(parents=True, exist_ok=True)
    nb = _make_valid_notebook(
        code_source=(
            "%matplotlib inline\n"
            "import math\n"
            "if True:\n"
            "    !echo clean\n"
            "val = math.sqrt(4.0)\n"
        ),
        outputs=[{"output_type": "stream", "name": "stdout", "text": ["val=2.0\n"]}],
    )
    (repo / "notebooks" / "clean_demo.ipynb").write_text(
        json.dumps(nb, indent=2),
        encoding="utf-8",
    )

    # Clean binary artifacts (.npz & .pkl)
    (repo / "lookup_tables").mkdir(parents=True, exist_ok=True)
    np.savez(
        repo / "lookup_tables" / "clean_pvt.npz",
        P_grid=np.linspace(1e5, 1e7, 5),
        metadata=np.array(
            json.dumps(
                {
                    "region": "Algerian Sahara",
                    "author": "Phd. PE. S. E. ZARITA",
                    "project": "PipeTwin-450",
                }
            )
        ),
    )
    pchip = PchipInterpolator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.6, 1.0]))
    joblib.dump(pchip, repo / "data" / "clean_shape_model.pkl")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial clean PipeTwin-450 release snapshot")
    return repo


# ==============================================================================
# Gate R-1: Leak Scanner Positive Detections & Mandatory Override Allowances
# ==============================================================================


class TestGateR1LeakScanner:
    """Verify Gate R-1 catches all forbidden tokens and honors mandatory user overrides."""

    @pytest.mark.parametrize(
        "label,sample_text,expected_rule",
        [
            ("kba_word", "Station " + "KB" + "A inlet pressure", "kba"),
            ("kba_snake", "col = '" + "kb" + "a_inlet_Pa'", "kba"),
            ("hrm_word", "Downstream " + "HR" + "M pressure", "hrm"),
            ("hrm_snake", "enable_" + "hr" + "m_T_deadband = True", "hrm"),
            ("krechba", "Field " + "Kre" + "chba compressor", "krechba"),
            ("hassi", "Hub " + "Ha" + "ssi station", "hassi"),
            ("rmel_ascii", "Station " + "R'" + "Mel", "rmel"),
            ("rmel_curly", "Station " + "R\u2019" + "Mel", "rmel"),
            ("boumerdes_ascii", "Lab in " + "Boumer" + "des", "boumerdes"),
            ("boumerdes_accent", "Lab in " + "Boumerd" + "\u00e8s", "boumerdes"),
            ("tizi_ouzou", "Branch " + "Tizi " + "Ouzou", "tizi_ouzou"),
            ("isg_word", "import engine as " + "IS" + "G", "isg"),
            ("isg_env", "env['" + "IS" + "G_SKIP_AUTO_RUN'] = '1'", "isg"),
            ("in_salah_space", "Operator " + "In " + "Salah Gas", "in_salah"),
            ("in_salah_dash", "logo = '" + "In-" + "Salah-Gas.png'", "in_salah"),
            ("sonatrach", "Partner " + "Sona" + "trach", "sonatrach"),
            ("cndg", "Dispatch " + "CN" + "DG center", "cndg"),
            ("gr3", "Trunkline " + "GR" + "3 corridor", "gr3"),
            ("gmd", "Division " + "GM" + "D operations", "gmd"),
            ("linux_home", "path = '/ho" + "me/zar" + "ita/foo/bar.py'", "linux_home_path"),
            ("windows_users", "path = 'C:\\" + "Users\\alice\\repo'", "windows_users_path"),
            ("windows_users_escaped", 'path = "C:\\\\' + 'Users\\\\bob\\\\data"', "windows_users_path"),
            ("stable_folder", "folder = 'PIPELINE (" + "STABLE " + "3-9-26)'", "legacy_stable_folder"),
            ("kba_hrm_pair", "title = '" + "KB" + "A-" + "HR" + "M Pipeline'", "legacy_station_pair"),
        ],
    )
    def test_catches_forbidden_tokens(self, label: str, sample_text: str, expected_rule: str) -> None:
        violations = vr.scan_text_for_leaks(f"clean line\n{sample_text}\n", "sample.py")
        rules = {v.rule for v in violations}
        assert expected_rule in rules, f"[{label}] Expected rule {expected_rule!r}, got {rules}"
        matching = [v for v in violations if v.rule == expected_rule]
        assert matching[0].file == "sample.py"
        assert matching[0].location == "line 2"
        assert matching[0].snippet

    @pytest.mark.parametrize(
        "allowed_text",
        [
            "Algerian Sahara natural gas transmission trunkline",
            "Saharan diurnal ambient temperature cycle in Algeria",
            "Algerian desert pipeline digital twin (PipeTwin-450)",
            "Author: Phd. PE. S. E. ZARITA",
            "Copyright (c) 2026 Phd. PE. S. E. ZARITA",
            "Maintainer: ZARITA <author@pipetwin.org>",
            "outlet_trip_pressure_barg = 40.0",
            "enable_outlet_T_deadband = True",
            "data/scada_transient_317h.csv and data/elevation_profile.csv",
        ],
    )
    def test_allows_algerian_sahara_and_author_zarita(self, allowed_text: str) -> None:
        violations = vr.scan_text_for_leaks(allowed_text, "README.md")
        assert violations == [], f"Unexpected false positive on {allowed_text!r}: {violations}"

    def test_catches_leaked_filename(self) -> None:
        bad_name = "data/" + "KB" + "A-" + "HR" + "M - " + "KB" + "A.csv"
        violations = vr.scan_filename_for_leaks(bad_name)
        assert len(violations) >= 1
        assert all(v.location == "filename" for v in violations)

    def test_catches_leaked_npz_keys_and_metadata(self, tmp_path: Path) -> None:
        leaked_key = "kb" + "a_pressure_grid"
        leaked_meta = json.dumps({"operator": "Sona" + "trach", "path": "/ho" + "me/zar" + "ita/pvt"})
        npz_path = tmp_path / "leaked.npz"
        np.savez(
            npz_path,
            **{
                leaked_key: np.array([1.0, 2.0]),
                "metadata": np.array(leaked_meta),
            },
        )
        violations = vr.scan_npz_for_leaks(npz_path, "lookup_tables/leaked.npz")
        rules = {v.rule for v in violations}
        assert "kba" in rules
        assert "sonatrach" in rules
        assert "linux_home_path" in rules

    def test_allows_clean_npz_with_sahara_and_author(self, tmp_path: Path) -> None:
        npz_path = tmp_path / "clean.npz"
        np.savez(
            npz_path,
            P_grid=np.linspace(1e5, 1e7, 10),
            metadata=np.array(
                json.dumps(
                    {
                        "region": "Algerian Sahara",
                        "author": "Phd. PE. S. E. ZARITA",
                    }
                )
            ),
        )
        assert vr.scan_npz_for_leaks(npz_path, "lookup_tables/clean.npz") == []

    def test_catches_leaked_pkl_keys_and_values(self, tmp_path: Path) -> None:
        pkl_path = tmp_path / "leaked_dict.pkl"
        payload = {
            "hr" + "m_calibration": 0.99,
            "site": "In " + "Salah",
            "nested": {"workstation": "/ho" + "me/zar" + "ita/models"},
        }
        pkl_path.write_bytes(pickle.dumps(payload))
        violations = vr.scan_pkl_for_leaks(pkl_path, "data/leaked_dict.pkl")
        rules = {v.rule for v in violations}
        assert "hrm" in rules
        assert "in_salah" in rules
        assert "linux_home_path" in rules

    def test_catches_leaked_joblib_object_and_allows_clean_pchip(self, tmp_path: Path) -> None:
        clean_pkl = tmp_path / "clean_pchip.pkl"
        pchip = PchipInterpolator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.55, 1.0]))
        joblib.dump(pchip, clean_pkl)
        assert vr.scan_pkl_for_leaks(clean_pkl, "data/clean_pchip.pkl") == []

        dirty_pkl = tmp_path / "dirty_joblib.pkl"
        joblib.dump(
            {
                "coeffs": np.array([1.0, 2.0, 3.0]),
                "source_tag": "Sona" + "trach_" + "KB" + "A",
            },
            dirty_pkl,
        )
        violations = vr.scan_pkl_for_leaks(dirty_pkl, "data/dirty_joblib.pkl")
        rules = {v.rule for v in violations}
        assert "sonatrach" in rules
        assert "kba" in rules

    def test_default_exempt_paths_are_strictly_two_release_gate_files(self) -> None:
        assert vr.DEFAULT_EXEMPT_PATHS == frozenset(
            {
                "scripts/verify_release.py",
                "tests/test_release_gates.py",
            }
        )

    def test_exemption_allows_release_gate_files_while_blocking_other_files(
        self, tmp_path: Path
    ) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "exempt_repo")
        (repo / "scripts").mkdir(parents=True, exist_ok=True)
        (repo / "tests").mkdir(parents=True, exist_ok=True)
        (repo / "scripts" / "verify_release.py").write_text(
            "RULE = r'" + "Sona" + "trach'\n",
            encoding="utf-8",
        )
        (repo / "tests" / "test_release_gates.py").write_text(
            "SAMPLE = '" + "KB" + "A'\n",
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "test: add release gate scripts")

        r1_res, violations = vr.run_gate_r1(repo)
        assert r1_res.passed, f"Exempt release gate files should not self-trigger: {violations}"
        r4_res = vr.run_gate_r4(repo)
        assert r4_res.passed, f"Exempt release gate diffs should not trigger Gate R-4: {r4_res.details}"

        # Non-exempt file with the exact same token MUST fail Gate R-1
        (repo / "scripts" / "other_script.py").write_text(
            "RULE = r'" + "Sona" + "trach'\n",
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        r1_bad, bad_violations = vr.run_gate_r1(repo)
        assert not r1_bad.passed
        assert any(v.file == "scripts/other_script.py" for v in bad_violations)


# ==============================================================================
# Gate R-3: Size Limit, Link Checker, Notebook Validator, SCADA Data, Clean Tree
# ==============================================================================


class TestGateR3Hygiene:
    """Verify Gate R-3 checks artifact sizes, Markdown links, notebooks, SCADA CSV, & git tree."""

    def test_size_gate_boundary_5_mib(self, tmp_path: Path) -> None:
        ok_file = tmp_path / "exact_5mib.bin"
        ok_file.write_bytes(b"\x00" * vr.MAX_FILE_SIZE_BYTES)
        assert vr.check_artifact_sizes(tmp_path, ["exact_5mib.bin"]) == []

        big_file = tmp_path / "over_5mib.bin"
        big_file.write_bytes(b"\x00" * (vr.MAX_FILE_SIZE_BYTES + 1))
        issues = vr.check_artifact_sizes(tmp_path, ["over_5mib.bin"])
        assert len(issues) == 1
        assert "over_5mib.bin" in issues[0]
        assert "5.00 MiB" in issues[0]

    def test_markdown_link_checker_catches_broken_and_untracked_links(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo")
        tracked = vr.get_tracked_files(repo)
        n_md, n_links, broken = vr.check_markdown_links(repo, tracked)
        assert n_md == 5
        assert n_links >= 6
        assert broken == []

        # Create an untracked file on disk and link to it, plus a completely missing file
        (repo / "docs" / "untracked_secret.md").write_text("# Untracked\n", encoding="utf-8")
        (repo / "docs" / "architecture.md").write_text(
            "# Architecture\n\n"
            "- [Broken](missing_page.md)\n"
            "- [Untracked](untracked_secret.md)\n"
            "- [Escape](../../outside.md)\n"
            "```markdown\n[IgnoredInFence](does_not_exist.md)\n```\n"
            "Inline `[IgnoredInline](nope.md)`.\n",
            encoding="utf-8",
        )
        _n_md, _n_links, broken_after = vr.check_markdown_links(repo, tracked)
        assert len(broken_after) == 3
        joined = "\n".join(broken_after)
        assert "missing_page.md" in joined
        assert "untracked_secret.md" in joined
        assert "outside.md" in joined
        assert "does_not_exist.md" not in joined
        assert "nope.md" not in joined

    def test_notebook_validator_passes_clean_magics_and_catches_syntax_and_leaked_outputs(
        self, tmp_path: Path
    ) -> None:
        # 1. Valid notebook with line magics, indented shell escapes, %%time, and %%bash
        nb_ok = _make_valid_notebook(
            code_source=(
                "%%time\n"
                "%matplotlib inline\n"
                "if True:\n"
                "    !pip install -q tqdm\n"
                "pwd_out = !pwd\n"
                "x = [i * 2 for i in range(5)]\n"
            ),
            outputs=[{"output_type": "stream", "name": "stdout", "text": ["OK\n"]}],
        )
        nb_ok["cells"].append(
            {
                "id": "cell-2-bash",
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "source": "%%bash\necho 'shell cell ignored by ast.parse'\n",
                "outputs": [],
            }
        )
        ok_path = tmp_path / "valid.ipynb"
        ok_path.write_text(json.dumps(nb_ok), encoding="utf-8")
        assert vr.validate_notebook_file(ok_path, "notebooks/valid.ipynb") == []

        # 2. Syntax error in code cell
        nb_bad_syntax = _make_valid_notebook(code_source="def broken(:\n    pass\n")
        syn_path = tmp_path / "bad_syntax.ipynb"
        syn_path.write_text(json.dumps(nb_bad_syntax), encoding="utf-8")
        syn_issues = vr.validate_notebook_file(syn_path, "notebooks/bad_syntax.ipynb")
        assert any("SyntaxError" in msg for msg in syn_issues)

        # 3. Leaked workstation path inside cell output
        leaked_out_path = "/ho" + "me/zar" + "ita/anaconda3/lib/site.py"
        nb_leaked_out = _make_valid_notebook(
            code_source="print('ok')\n",
            outputs=[
                {
                    "output_type": "stream",
                    "name": "stderr",
                    "text": [f"Warning in {leaked_out_path}:42\n"],
                }
            ],
        )
        leak_path = tmp_path / "leaked_output.ipynb"
        leak_path.write_text(json.dumps(nb_leaked_out), encoding="utf-8")
        out_issues = vr.validate_notebook_file(leak_path, "notebooks/leaked_output.ipynb")
        assert any("linux_home_path" in msg for msg in out_issues)

        # 4. Malformed nbformat schema (missing execution_count & wrong nbformat version)
        bad_schema = {"nbformat": 3, "nbformat_minor": 0, "metadata": {}, "cells": []}
        schema_path = tmp_path / "bad_schema.ipynb"
        schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
        schema_issues = vr.validate_notebook_file(schema_path, "notebooks/bad_schema.ipynb")
        assert any("nbformat == 4" in msg for msg in schema_issues)

    def test_required_scada_and_elevation_checks(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo")
        tracked = vr.get_tracked_files(repo)
        assert vr.check_required_data_files(repo, tracked) == []

        # Inject a YYYY-MM-DD calendar date and an enterprise token into SCADA CSV
        scada = repo / "data" / "scada_transient_317h.csv"
        scada.write_text(
            "DATE,INLET Q,INLET P,INLET T,OUTLET Q,OUTLET P,OUTLET T\n"
            "2026-02-06 00:00:00,114.11,70.05,49.86,113.88,64.77,18.08\n"
            "# " + "Sona" + "trach SCADA\n",
            encoding="utf-8",
        )
        issues = vr.check_required_data_files(repo, tracked)
        joined = "\n".join(issues)
        assert "2026-02-06" in joined
        assert "sonatrach" in joined

    @pytest.mark.parametrize(
        "forbidden_path",
        [
            "GUI/main.py",
            "GUI.py",
            "assets/logo.png",
            "docs/gui_and_tests/README.md",
            "docs/latex/chapters/ch13_gui.tex",
            "scripts/run_engine_gui_benchmarks.py",
            "benchmarks/engine_gui_vv_report.json",
            "tests/test_gui_headless.py",
            "app/window.ui",
            "app/icons.qrc",
        ],
    )
    def test_gui_exclusion_blocks_gui_paths_and_assets(
        self, tmp_path: Path, forbidden_path: str
    ) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_gui_path")
        target = repo / forbidden_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# placeholder\n", encoding="utf-8")
        _git(repo, "add", ".")

        res = vr.run_gate_r3(repo)
        assert not res.passed, f"Expected Gate R-3 to block {forbidden_path!r}"
        assert any(forbidden_path in line for line in res.details)

    @pytest.mark.parametrize(
        "rel_file,bad_content,expected_rule",
        [
            ("requirements.txt", "numpy>=1.26\nPyQt6>=6.6.0\n", "pyqt6_ref"),
            ("pyproject.toml", 'dependencies = ["PyQt6>=6.6.0"]\n', "pyqt6_ref"),
            ("engine/helper.py", "from PyQt5.QtWidgets import QWidget\n", "pyqt5_ref"),
            ("engine/helper.py", "import PySide6\n", "pyside_ref"),
            ("engine/helper.py", "from GUI.main_window import PipelineSimulatorGUI\n", "from_gui_import"),
            ("engine/helper.py", "import GUI\n", "import_gui"),
        ],
    )
    def test_gui_exclusion_blocks_qt_and_gui_code_references(
        self, tmp_path: Path, rel_file: str, bad_content: str, expected_rule: str
    ) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_gui_code")
        target = repo / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(bad_content, encoding="utf-8")
        _git(repo, "add", ".")

        res = vr.run_gate_r3(repo)
        assert not res.passed, f"Expected Gate R-3 to block {rel_file!r} ({expected_rule})"
        joined = "\n".join(res.details)
        assert rel_file in joined
        assert expected_rule in joined

    def test_gui_exclusion_allows_guides_eda_studio_and_exempt_release_gates(
        self, tmp_path: Path
    ) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_gui_allowed")

        # Guides containing `guide` (must NOT falsely trigger on `_gui` / `gui`)
        (repo / "docs" / "data_generation_guide.md").write_text(
            "# Data Generation Guide\n\nSee [Architecture](architecture.md).\n",
            encoding="utf-8",
        )
        (repo / "docs" / "eda_studio_guide.md").write_text(
            "# EDA Studio Guide\n\nSee [Architecture](architecture.md).\n",
            encoding="utf-8",
        )
        # Streamlit EDA Studio (must remain allowed)
        (repo / "eda_studio").mkdir(parents=True, exist_ok=True)
        (repo / "eda_studio" / "app.py").write_text(
            "import streamlit as st\n# Guide link: docs/data_generation_guide.md\n",
            encoding="utf-8",
        )
        # Clean dependency manifests
        (repo / "requirements.txt").write_text("numpy>=1.26.0\nstreamlit>=1.35.0\n", encoding="utf-8")
        (repo / "pyproject.toml").write_text(
            '[project]\nname = "pipetwin-450"\ndependencies = ["numpy>=1.26.0"]\n',
            encoding="utf-8",
        )
        # Exempt release-gate files may reference GUI/PyQt6 in their own rule definitions
        (repo / "scripts").mkdir(parents=True, exist_ok=True)
        (repo / "tests").mkdir(parents=True, exist_ok=True)
        (repo / "scripts" / "verify_release.py").write_text(
            'BLOCK = ("PyQt6", "PySide6", "from GUI", "import GUI")\n',
            encoding="utf-8",
        )
        (repo / "tests" / "test_release_gates.py").write_text(
            'SAMPLE = "PyQt6>=6.6.0"\n',
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "feat: add guides and eda studio without desktop GUI")

        res = vr.run_gate_r3(repo, strict=True)
        assert res.passed, f"Expected Gate R-3 PASS for guides & eda_studio, got: {res.details}"
        assert vr.main(["--repo-root", str(repo), "--skip-tests"]) == 0


# ==============================================================================
# Gate R-4: Git History & HEAD Identity Audit
# ==============================================================================


class TestGateR4GitHistory:
    """Verify Gate R-4 checks single-commit squashes, multi-commit history, and HEAD identity."""

    def test_passes_clean_single_commit_with_zarita_author(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_clean")
        res = vr.run_gate_r4(repo)
        assert res.passed, f"Expected Gate R-4 PASS, got: {res.details}"

    def test_fails_leaked_head_commit_message_or_email(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo_bad_head"
        _init_git_repo(
            repo,
            author_name="Phd. PE. S. E. ZARITA",
            author_email="eng@" + "sona" + "trach.dz",
        )
        (repo / "README.md").write_text("# PipeTwin-450\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "chore: initial " + "KB" + "A-" + "HR" + "M import")
        res = vr.run_gate_r4(repo)
        assert not res.passed
        joined = "\n".join(res.details)
        assert "sonatrach" in joined
        assert "kba" in joined or "legacy_station_pair" in joined

    def test_fails_multi_commit_with_historical_leak_even_after_deletion(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_hist")
        secret_file = repo / "docs" / "temp_note.md"
        secret_file.write_text("Operator: " + "In " + "Salah Gas\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "docs: add note")

        # Remove the leaked file in a subsequent commit; tree is now clean, history is NOT
        secret_file.unlink()
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "docs: remove note")

        r1_res, _ = vr.run_gate_r1(repo)
        assert r1_res.passed, "Working tree should pass Gate R-1 after deletion"

        r4_res = vr.run_gate_r4(repo)
        assert not r4_res.passed, "Gate R-4 must catch historical leak in git log -p"
        assert any("in_salah" in line for line in r4_res.details)

    def test_passes_clean_multi_commit_history(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "repo_multi_clean")
        (repo / "docs" / "extra.md").write_text(
            "# Extra\n\nAlgerian Sahara compressor thermodynamics.\n",
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "docs: add Saharan thermal note")
        res = vr.run_gate_r4(repo)
        assert res.passed, f"Expected clean multi-commit history PASS, got: {res.details}"


# ==============================================================================
# Gate R-2 Unit Tests (Numerical Invariance & Skip Mode) + End-to-End CLI Tests
# ==============================================================================


class TestGateR2AndCLI:
    """Verify Gate R-2 invariance checking and CLI exit code contracts (0, 1, 2)."""

    def test_gate_r2_targets_exclude_gui_and_include_core_suites(self) -> None:
        assert "tests/test_gui_headless.py" not in vr.R2_PYTEST_TARGETS
        assert not any("gui" in target.lower() for target in vr.R2_PYTEST_TARGETS)
        for expected in (
            "tests/data_generation/",
            "tests/eda_studio/",
            "tests/test_engine_core.py",
            "tests/test_engine_plotting_and_utils.py",
            "tests/test_engine_pvt_and_cal.py",
            "tests/test_v4_spec_acceptance.py",
            "tests/test_benchmarks.py",
            "tests/test_release_gates.py",
        ):
            assert expected in vr.R2_PYTEST_TARGETS

    def test_gate_r2_skip_tests_mode(self, tmp_path: Path) -> None:
        res = vr.run_gate_r2(tmp_path, skip_tests=True)
        assert res.passed
        assert "SKIPPED" in res.summary

    def test_numerical_invariance_checker_accepts_nominal_and_rejects_drift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        good_payload = {
            "steady_mass_flow_kg_s": 113.30,
            "steady_pressures_finite": True,
            "linepack_tonnes": 26777.16,
            "b4": {
                "capacitance_policy": "inlet",
                "k_c_engine_inlet": 0.9215,
                "eps_drift_inlet_kg_s": 1.605,
                "mean_station_rmse_inlet_bar": 0.1023,
                "k_c_inlet_in_valid_range": True,
                "converged": True,
            },
        }
        monkeypatch.setattr(
            vr.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(
                returncode=0,
                stdout="INVARIANCE_JSON:" + json.dumps(good_payload) + "\n",
                stderr="",
            ),
        )
        ok, msgs = vr.check_numerical_invariance(tmp_path)
        assert ok, msgs

        bad_payload = dict(good_payload)
        bad_payload["linepack_tonnes"] = 26770.0  # > 0.5 t drift
        bad_payload["b4"] = dict(good_payload["b4"], k_c_engine_inlet=1.25, k_c_inlet_in_valid_range=False)
        monkeypatch.setattr(
            vr.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(
                returncode=0,
                stdout="INVARIANCE_JSON:" + json.dumps(bad_payload) + "\n",
                stderr="",
            ),
        )
        ok_bad, errs_bad = vr.check_numerical_invariance(tmp_path)
        assert not ok_bad
        joined = "\n".join(errs_bad)
        assert "26770.000" in joined
        assert "1.2500" in joined

    def test_cli_exit_codes_0_1_2_and_json_report(self, tmp_path: Path) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "cli_repo")
        report_json = tmp_path / "gate_report.json"

        # 1. Clean repo -> exit 0
        rc_ok = vr.main(
            [
                "--repo-root",
                str(repo),
                "--skip-tests",
                "--check-git-history",
                "--json-report",
                str(report_json),
            ]
        )
        assert rc_ok == 0
        report = json.loads(report_json.read_text(encoding="utf-8"))
        assert [g["gate_id"] for g in report["gates"]] == ["R-1", "R-2", "R-3", "R-4"]
        assert all(g["passed"] for g in report["gates"])

        # 2. Gate R-3 failure (broken link) with clean R-1 -> exit 1
        (repo / "docs" / "architecture.md").write_text(
            "# Architecture\n\nSee [Missing](nonexistent.md).\n",
            encoding="utf-8",
        )
        rc_r3 = vr.main(["--repo-root", str(repo), "--skip-tests"])
        assert rc_r3 == 1

        # 3. Gate R-1 leak failure -> exit 2 (takes precedence over R-3)
        (repo / "docs" / "architecture.md").write_text(
            "# Architecture\n\nLeaked " + "Sona" + "trach reference and [Missing](nonexistent.md).\n",
            encoding="utf-8",
        )
        rc_r1 = vr.main(["--repo-root", str(repo), "--skip-tests"])
        assert rc_r1 == 2

    def test_strict_rejects_skip_tests_and_enforces_clean_tree(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _create_clean_synthetic_repo(tmp_path / "strict_repo")

        with pytest.raises(SystemExit) as exc_info:
            vr.main(["--repo-root", str(repo), "--strict", "--skip-tests"])
        assert exc_info.value.code == 2

        # Mock Gate R-2 so we can test --strict dirty working tree quickly
        monkeypatch.setattr(
            vr,
            "run_gate_r2",
            lambda *a, **kw: vr.GateResult("R-2", "Mocked R-2", True, "Mocked PASS"),
        )
        assert vr.main(["--repo-root", str(repo), "--strict"]) == 0

        # Dirty working tree must fail Gate R-3 under --strict (exit 1)
        (repo / "untracked_dirty.tmp").write_text("temp\n", encoding="utf-8")
        assert vr.main(["--repo-root", str(repo), "--strict"]) == 1

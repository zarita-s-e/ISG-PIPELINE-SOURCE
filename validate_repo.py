#!/usr/bin/env python3
"""Top-level non-intrusive repository validation & smoke-test suite.

Usage:
    ./venv/bin/python validate_repo.py [--skip-pytest] [--skip-e2e]

Checks performed:
  (a) Required field CSVs, CoolProp .npz PVT lookup table, and PCHIP .pkl model exist & load.
  (b) All JSON, YAML, Jupyter .ipynb, and shell runner files parse cleanly.
  (c) All Markdown relative links in README.md, AGENTS.md, docs/**/*.md, specs/**/*.md, and archive/README.md resolve on disk.
  (d) Shared mutable files (configs/simulation_config.json)
      have identical SHA-256 digests before and after validation, with zero temp files left behind.
  (e) Full pytest suite passes under headless Matplotlib (MPLBACKEND=Agg).
  (f) Isolated tempfile.TemporaryDirectory() end-to-end smoke check:
      steady-state solve -> short transient simulation -> 1-scenario Phase 1 generation
      -> Phase 2 ML preparation (run_prepare_ml) -> QA analysis (run_qa) & extract_stats.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data_and_models() -> str:
    """(a) Verify required configs, field CSVs, PVT lookup table, and PCHIP model exist & load."""
    import joblib
    import numpy as np
    import pandas as pd

    sim_cfg_path = REPO_ROOT / "configs" / "simulation_config.json"
    if not sim_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {sim_cfg_path}")
    sim_cfg = json.loads(sim_cfg_path.read_text(encoding="utf-8"))
    for req_key in ("diameter", "roughness", "n_nodes", "pvt_file", "elevation_file"):
        if req_key not in sim_cfg:
            raise KeyError(f"configs/simulation_config.json missing required key: {req_key}")

    elev_path = REPO_ROOT / "data" / "elevation_profile.csv"
    elev_df = pd.read_csv(elev_path)
    if not {"x", "z"}.issubset(elev_df.columns) or len(elev_df) < 2:
        raise ValueError(f"Invalid elevation profile schema in {elev_path}")

    scada_path = REPO_ROOT / "data" / "scada_transient_317h.csv"
    scada_df = pd.read_csv(scada_path)
    scada_df.columns = [c.strip() for c in scada_df.columns]
    req_scada_cols = {"TIME_H", "INLET Q", "INLET P", "INLET T", "OUTLET Q", "OUTLET P", "OUTLET T"}
    if scada_df.empty or not req_scada_cols.issubset(scada_df.columns):
        raise ValueError(f"Invalid SCADA benchmark CSV schema in {scada_path}")

    pkl_path = REPO_ROOT / "data" / "temperature_shape_model.pkl"
    temp_model = joblib.load(pkl_path)
    mid_val = float(temp_model(0.5))
    if not np.isfinite(mid_val):
        raise ValueError("temperature_shape_model.pkl returned non-finite value at s=0.5")

    npz_path = (
        REPO_ROOT
        / "lookup_tables"
        / "gas_properties_mixture_Methane_96.4pct_Nitrogen_2.2pct_Ethane_1.2pct_table.npz"
    )
    with np.load(npz_path, allow_pickle=True) as npz:
        for key in ("P_grid", "T_grid", "rho_grid", "drho_dp_grid", "viscosity_grid", "z_factor_grid"):
            if key not in npz:
                raise KeyError(f"PVT table missing '{key}' array")
        if npz["rho_grid"].ndim != 2:
            raise ValueError(f"Unexpected rho_grid shape: {npz['rho_grid'].shape}")
        grid_shape = npz["rho_grid"].shape

    vv_report_path = REPO_ROOT / "benchmarks" / "engine_vv_report.json"
    if not vv_report_path.is_file():
        raise FileNotFoundError(f"Missing {vv_report_path}")
    vv_report = json.loads(vv_report_path.read_text(encoding="utf-8"))
    if not vv_report.get("overall_gates_passed"):
        raise ValueError(f"Engine V&V report overall_gates_passed is not True in {vv_report_path}")

    bench_script = REPO_ROOT / "scripts" / "run_engine_benchmarks.py"
    if not bench_script.is_file():
        raise FileNotFoundError(f"Missing {bench_script}")

    return (
        f"elevation ({len(elev_df)} pts), SCADA CSV ({len(scada_df)} rows), PCHIP model, "
        f"PVT grid {grid_shape[0]}x{grid_shape[1]}, V&V report OK"
    )


def check_structured_files_and_scripts() -> str:
    """(b) Parse all JSON, YAML, .ipynb notebooks, and syntax-check root .sh scripts."""
    import yaml

    skip_dirs = {"venv", ".git", ".pytest_cache", "__pycache__"}
    counts = {"json": 0, "yaml": 0, "ipynb": 0, "sh": 0}

    for path in sorted(REPO_ROOT.rglob("*")):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        try:
            if path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
                counts["json"] += 1
            elif path.suffix in {".yaml", ".yml"}:
                yaml.safe_load(path.read_text(encoding="utf-8"))
                counts["yaml"] += 1
            elif path.suffix == ".ipynb":
                nb = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(nb, dict) or "cells" not in nb:
                    raise ValueError("Notebook JSON missing 'cells' array")
                counts["ipynb"] += 1
        except Exception as exc:
            raise ValueError(f"Failed to parse {rel}: {exc}") from exc

    sh_paths: List[Path] = sorted(
        set(REPO_ROOT.glob("*.sh"))
        | set((REPO_ROOT / "scripts").glob("*.sh"))
        | set((REPO_ROOT / "archive" / "legacy_scripts").glob("*.sh"))
    )
    for sh_path in sh_paths:
        proc = subprocess.run(
            ["bash", "-n", str(sh_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Bash syntax error in {sh_path.relative_to(REPO_ROOT)}: {proc.stderr.strip()}"
            )
        counts["sh"] += 1

    return (
        f"{counts['json']} JSON, {counts['yaml']} YAML, "
        f"{counts['ipynb']} ipynb, {counts['sh']} shell scripts"
    )


def check_markdown_links() -> str:
    """(c) Verify all relative links in README.md, AGENTS.md, docs/, specs/, and archive/README.md resolve."""
    md_files: List[Path] = []
    for root_md in ("README.md", "AGENTS.md"):
        p = REPO_ROOT / root_md
        if not p.is_file():
            raise FileNotFoundError(f"Missing required root doc: {root_md}")
        md_files.append(p)
    for sub_dir_name in ("docs", "specs"):
        sub_dir = REPO_ROOT / sub_dir_name
        if sub_dir.is_dir():
            md_files.extend(sorted(sub_dir.rglob("*.md")))
    for extra_md in (
        REPO_ROOT / "archive" / "README.md",
        REPO_ROOT / "kaggle" / "README.md",
    ):
        if extra_md.is_file():
            md_files.append(extra_md)

    fence_re = re.compile(r"(`{3,}).*?\1", re.DOTALL)
    inline_re = re.compile(r"`[^`\n]+`")
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    external_prefixes = (
        "#",
        "http://",
        "https://",
        "mailto:",
        "file://",
        "conversation://",
    )

    total_links = 0
    broken: List[str] = []

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        cleaned = inline_re.sub("", fence_re.sub("", text))
        for match in link_re.finditer(cleaned):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith(external_prefixes):
                continue
            clean_target = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean_target:
                continue
            clean_target = urllib.parse.unquote(clean_target)
            total_links += 1
            resolved = (md_path.parent / clean_target).resolve()
            if not resolved.exists():
                rel_md = md_path.relative_to(REPO_ROOT)
                broken.append(f"{rel_md} -> {raw_target}")

    if broken:
        preview = "; ".join(broken[:10])
        raise FileNotFoundError(
            f"{len(broken)} broken Markdown link(s): {preview}"
        )

    return f"{total_links} relative links verified across {len(md_files)} Markdown files"


def run_pytest_suite() -> str:
    """(e) Execute pytest across tests/ and data_generation/tests/ in headless mode."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        output = (proc.stdout + "\n" + proc.stderr).strip()
        raise RuntimeError(f"pytest failed (exit {proc.returncode}):\n{output}")

    summary_line = ""
    for line in reversed(proc.stdout.splitlines()):
        if line.strip():
            summary_line = line.strip()
            break
    return summary_line or "pytest passed"


def run_e2e_smoke() -> str:
    """(f) Run isolated TemporaryDirectory steady-state, transient, Phase-1, Phase-2, and QA checks."""
    os.environ.setdefault("MPLBACKEND", "Agg")

    import importlib.util
    import numpy as np
    import pandas as pd

    import engine as pipe_engine
    from engine.boundary_conditions import BoundaryConditions
    from data_generation.analysis.qa_analysis import run_qa
    from data_generation.cli import _sample_scenarios
    from data_generation.config import load_ml_prep_config, load_simulation_config
    from data_generation.ml_prep.ml_prep import run_prepare_ml
    from data_generation.simulation.manifest import ManifestManager
    from data_generation.simulation.runner import run_single_scenario
    from data_generation.simulation.serialization import save_trajectory
    from data_generation.simulation.validation import validate_result

    def _load_compute_ml_stats():
        for cand in (
            REPO_ROOT / "archive" / "legacy_scripts" / "extract_stats.py",
            REPO_ROOT / "extract_stats.py",
        ):
            if cand.is_file():
                spec = importlib.util.spec_from_file_location("extract_stats", cand)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod.compute_ml_stats
        raise FileNotFoundError("extract_stats.py not found in archive/legacy_scripts/ or repo root")

    compute_ml_stats = _load_compute_ml_stats()

    sim_json = json.loads(
        (REPO_ROOT / "configs" / "simulation_config.json").read_text(encoding="utf-8")
    )

    with tempfile.TemporaryDirectory(prefix="pipetwin_validate_") as tmp:
        tmp_path = Path(tmp)

        # 1. Engine steady-state + short 600 s transient smoke check
        pipeline_cfg = pipe_engine.PipelineConfig(
            length=450085.0,
            diameter=float(sim_json["diameter"]),
            roughness=float(sim_json["roughness"]),
            elevation_change=0.0,
            n_nodes=int(sim_json["n_nodes"]),
        )
        fluid_cfg = pipe_engine.FluidConfig(name=sim_json["fluid_name"], viscosity=None)
        data_files = pipe_engine.DataFilesConfig(
            pvt_lookup_file=str(REPO_ROOT / sim_json["pvt_file"]),
            elevation_file=str(REPO_ROOT / sim_json["elevation_file"]),
        )
        op_cond = pipe_engine.OperatingConditions(
            mass_flow=110.0,
            p_inlet=float(sim_json["p_inlet"]),
            p_outlet=float(sim_json["p_outlet"]),
            T_inlet=float(sim_json["T_inlet"]),
            T_outlet=float(sim_json["T_outlet"]),
            outlet_trip_pressure=float(sim_json.get("outlet_trip_pressure_barg", 40.0)) * 1e5
            + 101325.0,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            pipeline_cfg.dz_array = pipe_engine.load_elevation_profile(data_files, pipeline_cfg)
            rho_fn, _, visc_fn = pipe_engine.create_property_functions_from_npz(
                data_files, fluid_cfg
            )
            fluid_cfg.viscosity_func = visc_fn
            fric_fn = pipe_engine.create_friction_factor_function(
                pipeline_cfg, fluid_cfg, rho_fn, verbose=False
            )
            p_prof = pipe_engine.solve_steady_state(
                pipeline_cfg, fluid_cfg, op_cond, rho_fn, fric_fn, fixed_mass_flow=False
            )

        ss_flow = float(op_cond.mass_flow)
        if not np.isfinite(ss_flow) or ss_flow <= 0.0 or not np.all(np.isfinite(p_prof)):
            raise RuntimeError(f"Invalid steady-state solution: mass_flow={ss_flow}")

        bc = BoundaryConditions(
            inlet_flow_func=lambda t, q=ss_flow: q,
            outlet_flow_func=lambda t, q=ss_flow: q * (1.0 + 0.02 * min(t / 300.0, 1.0)),
            Tinlet_func=lambda t, tin=op_cond.T_inlet: tin,
            Toutlet_func=lambda t, tout=op_cond.T_outlet: tout,
        )
        short_sim_cfg = pipe_engine.SimulationConfig(
            t_end=600.0,
            rtol=1e-5,
            atol=1e-5,
            max_step=30.0,
            use_lookup_table=False,
            use_lru_cache=False,
        )
        setattr(short_sim_cfg, "min_pressure_Pa", 1_000_000.0)
        setattr(short_sim_cfg, "n_nodes", pipeline_cfg.n_nodes)

        with contextlib.redirect_stdout(io.StringIO()):
            trans_res = pipe_engine.run_pipeline_simulation(
                pipeline_config=pipeline_cfg,
                fluid_config=fluid_cfg,
                operating_cond=op_cond,
                sim_config=short_sim_cfg,
                data_files_config=data_files,
                boundary_conditions_override=bc,
                fixed_mass_flow=False,
            )

        if (
            len(trans_res["times"]) < 2
            or not np.all(np.isfinite(trans_res["pressures"]))
            or not np.all(np.isfinite(trans_res["mass_flows"]))
        ):
            raise RuntimeError("Short transient simulation produced invalid outputs")

        # 2. 1-scenario Phase 1 -> Phase 2 ML prep -> QA analysis + extract_stats
        phase1_dir = tmp_path / "phase1"
        phase2_dir = tmp_path / "phase2_ml"

        with contextlib.redirect_stdout(io.StringIO()):
            gen_cfg = load_simulation_config(
                str(REPO_ROOT / "data_generation" / "configs" / "simulation.yaml")
            )
            gen_cfg.save_full_state = False
            # Fast smoke grid + 30 h horizon ensures full 1 h history + 24 h forecast windows
            gen_cfg.simulator.n_nodes = 21
            gen_cfg.simulator.max_step = 60.0
            gen_cfg.simulator.t_end = 108000.0

            sample_args = argparse.Namespace(scenario_family="inlet_reduction")
            scenarios = _sample_scenarios(gen_cfg, 1, seed=42, args=sample_args)
            if len(scenarios) != 1:
                raise RuntimeError("Failed to sample 1 smoke-test scenario")

            scenario = scenarios[0]
            sim_result = run_single_scenario(scenario, gen_cfg)
            val_result = validate_result(sim_result, scenario, gen_cfg)
            if sim_result.status != "SUCCESS" or val_result.status != "ACCEPTED":
                raise RuntimeError(
                    f"Phase 1 smoke scenario failed validation: "
                    f"{sim_result.status} / {val_result.status} ({val_result.reason})"
                )

            traj_out = phase1_dir / "trajectories" / f"{scenario.scenario_id}.parquet"
            save_trajectory(sim_result, scenario, traj_out)
            manifest_mgr = ManifestManager(
                phase1_dir,
                generator_version="1.0.0",
                simulator_version="PipeTwin_4.1",
                config_hash="validate_repo_smoke",
            )
            manifest_mgr.append(
                scenario,
                val_result,
                str(traj_out),
                metadata={"generation_time_s": 0.0},
            )
            manifest_mgr.flush()

            ml_cfg = load_ml_prep_config(
                str(REPO_ROOT / "data_generation" / "configs" / "ml_prep.yaml")
            )
            run_prepare_ml(phase1_dir, phase2_dir, ml_cfg, seed=42)

            qa_results = run_qa(phase1_dir)

        p0_failures = [
            f for f in qa_results.get("failures", []) if f.get("severity") == "P0"
        ]
        if p0_failures:
            raise RuntimeError(f"QA analysis reported P0 failures: {p0_failures}")

        qa_out = tmp_path / "qa_report.json"
        qa_out.write_text(json.dumps(qa_results, indent=2, default=str), encoding="utf-8")

        ml_manifest = pd.read_parquet(phase2_dir / "ml_manifest.parquet")
        norm_path = phase2_dir / "metadata" / "normalization.json"
        if len(ml_manifest) != 1 or not norm_path.is_file():
            raise RuntimeError("Phase 2 ML output missing ml_manifest rows or normalization.json")

        ml_stats = compute_ml_stats(phase2_dir)
        if ml_stats["total_windows"] < 1 or "unknown" in ml_stats["windows_by_family"]:
            raise RuntimeError(f"Unexpected ML window stats: {ml_stats}")

    if Path(tmp).exists():
        raise RuntimeError(f"Temporary directory was not cleaned up: {tmp}")

    return (
        f"SS m_dot={ss_flow:.2f} kg/s, 600s transient OK, "
        f"Phase 1->2 ({ml_stats['total_windows']} windows) & QA (0 P0 failures)"
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-intrusive validation and smoke-test suite for the PipeTwin-450 repository."
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip running the pytest unit/integration test suite.",
    )
    parser.add_argument(
        "--skip-e2e",
        action="store_true",
        help="Skip the isolated TemporaryDirectory end-to-end simulation/ML smoke check.",
    )
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)

    watched_files: Dict[Path, str] = {}
    for rel in (
        "configs/simulation_config.json",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            watched_files[p] = _sha256(p)

    initial_root_entries = {p.name for p in REPO_ROOT.iterdir()}

    steps: List[Tuple[str, object]] = [
        ("Data, PVT & PCHIP model files", check_data_and_models),
        ("JSON, YAML, Notebook & Shell syntax", check_structured_files_and_scripts),
        ("Markdown relative link resolution", check_markdown_links),
    ]
    if not args.skip_pytest:
        steps.append(("Pytest suite (headless)", run_pytest_suite))
    if not args.skip_e2e:
        steps.append(("End-to-end physics -> ML -> QA smoke check", run_e2e_smoke))

    def verify_immutability_and_cleanliness() -> str:
        mutated = [
            str(p.relative_to(REPO_ROOT))
            for p, digest in watched_files.items()
            if not p.is_file() or _sha256(p) != digest
        ]
        if mutated:
            raise RuntimeError(
                f"Shared tracked file(s) mutated during validation: {mutated}"
            )
        after_entries = {p.name for p in REPO_ROOT.iterdir()}
        leftover = sorted((after_entries - initial_root_entries) - {"__pycache__"})
        if leftover:
            raise RuntimeError(
                f"Validation left new root-level files/directories behind: {leftover}"
            )
        return "configs/simulation_config.json unchanged; zero leftover temp files"

    steps.append(("Config immutability & workspace hygiene", verify_immutability_and_cleanliness))

    print("=" * 72)
    print(" PIPETWIN-450 REPOSITORY VALIDATION SUITE")
    print("=" * 72)

    t_start = time.time()
    failures: List[Tuple[str, str]] = []

    for idx, (label, fn) in enumerate(steps, start=1):
        t0 = time.time()
        try:
            detail = fn()  # type: ignore[operator]
            dt = time.time() - t0
            print(f"  [PASS] ({idx}/{len(steps)}) {label} [{dt:.2f}s]")
            print(f"         {detail}")
        except Exception as exc:
            dt = time.time() - t0
            print(f"  [FAIL] ({idx}/{len(steps)}) {label} [{dt:.2f}s]")
            print(f"         {exc}")
            failures.append((label, str(exc)))

    total_dt = time.time() - t_start
    print("=" * 72)
    if failures:
        print(f" RESULT: FAILED ({len(failures)} check(s) failed in {total_dt:.2f}s)")
        print("=" * 72)
        return 1

    print(f" RESULT: ALL {len(steps)} CHECKS PASSED ({total_dt:.2f}s)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

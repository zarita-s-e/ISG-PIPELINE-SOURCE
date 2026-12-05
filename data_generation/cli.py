# ==============================================================================
# COMMAND LINE INTERFACE (CLI)
# ------------------------------------------------------------------------------
# User-facing entry point for both:
#   1. SPEC-DG-V4.1 Two-Phase Physics Pool & Projection Pipeline (§9.2):
#        - generate   --config <yaml> --campaign-id <id> --view-id <id> --workers <N> [--production] [--seal]
#        - prepare-ml --config <yaml> --view-id <id> --projection-tag <tag>
#        - audit      --view-id <id> --projection-tag <tag> [--smoke-dataloader] [--verify-steady-branch-grad] [--production]
#   2. Legacy Phase-1 / Phase-2 Pipeline (preserved 100% for backward compatibility
#      with existing data_generation/tests/ and validate_repo.py):
#        - generate   --config <yaml> --output <dir> [--n-scenarios N] ...
#        - prepare-ml --dataset <dir> --config <yaml> [--output <dir>] [--seed S]
#        - coverage   --dataset <dir>
#        - validate   --dataset <dir>
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from .config import (
    load_simulation_config,
    load_ml_prep_config,
    validate_simulation_config,
)
from .simulation.scenario import Scenario
from .simulation.distributions import (
    generate_lhs_operating_points,
    _get_steady_state_flow_bounds,
)
from .simulation.history import generate_history
from .simulation.events import generate_event, event_to_schedule
from .simulation.parallel import run_parallel
from .simulation.manifest import ManifestManager, compute_config_hash
from .simulation.serialization import save_metadata
from .ml_prep.coverage import compute_coverage_report, save_coverage_report
from .ml_prep.ml_prep import run_prepare_ml

from engine.data_structures import PipelineConfig, FluidConfig, OperatingConditions, DataFilesConfig
from engine.simulation import load_elevation_profile, create_property_functions_from_npz
from engine.friction import create_friction_factor_function
from engine.steady_state import solve_steady_state


# ==============================================================================
# Legacy Scenario Sampler & Commands (Preserved for Backward Compatibility)
# ==============================================================================


def _sample_scenarios(config, n_scenarios, seed, args=None):
    """
    Procedurally generate the definitions for N distinct legacy pipeline scenarios.
    """
    rng = np.random.default_rng(seed)
    scenarios = []

    if args and getattr(args, "scenario_family", None):
        families = [args.scenario_family]
        family_weights = [1.0]
    else:
        families = list(config.events.weights.keys())
        family_weights = list(config.events.weights.values())

    patterns = list(config.history.patterns.keys())
    pattern_weights = list(config.history.patterns.values())

    project_root = Path(__file__).parent.parent
    pvt_path = project_root / config.simulator.pvt_file
    elev_path = project_root / config.simulator.elevation_file

    pipeline_config = PipelineConfig(
        length=config.simulator.length,
        diameter=config.simulator.diameter,
        roughness=config.simulator.roughness,
        n_nodes=config.simulator.n_nodes,
        elevation_change=0.0,
    )
    data_files = DataFilesConfig(pvt_lookup_file=str(pvt_path), elevation_file=str(elev_path))
    pipeline_config.dz_array = load_elevation_profile(data_files, pipeline_config)
    fluid_config = FluidConfig(name=config.simulator.fluid_name, viscosity=None)
    rho_func, drho_dp_func, viscosity_func = create_property_functions_from_npz(data_files, fluid_config)
    fluid_config.viscosity_func = viscosity_func

    lhs_samples = generate_lhs_operating_points(
        n_scenarios * 10, config.envelope, config.parameter_sweep, seed=seed
    )

    accepted_scenarios = 0
    i = 0

    while accepted_scenarios < n_scenarios and i < len(lhs_samples):
        scenario_id = f"S{accepted_scenarios:06d}"

        s_seed = int(rng.integers(0, 2**32 - 1))
        s_rng = np.random.default_rng(s_seed)

        scenario_class = "A" if s_rng.random() < config.class_a_ratio else "B"
        family = s_rng.choice(families, p=family_weights)
        pattern = s_rng.choice(patterns, p=pattern_weights)

        steady_hold_dur_hr = config.steady_hold.duration_minutes / 60.0

        if family == "fsm_continuous":
            scenario_class = "A"
            pattern = "fsm_continuous"
            dyn_hist_dur_hr = s_rng.choice(config.history.duration_minutes) / 60.0
        elif scenario_class == "A":
            dyn_hist_dur_hr = 0.0
            pattern = "stable"
        else:
            dyn_hist_dur_hr = s_rng.choice(config.history.duration_minutes) / 60.0

        total_pre_incident_hr = steady_hold_dur_hr + dyn_hist_dur_hr
        sim_end = config.simulator.t_end
        sample = lhs_samples[i]

        ic = {
            "p_inlet": sample["p_inlet"],
            "p_outlet": sample["p_outlet"],
            "T_inlet": sample["T_inlet"],
            "T_outlet": sample["T_outlet"],
        }

        roughness_mult = sample["roughness_multiplier"]
        kc_mult = sample["kc_multiplier"]
        drift_val = sample["inlet_drift_kg_s"]

        friction_func = create_friction_factor_function(
            pipeline_config, fluid_config, rho_func, verbose=False, roughness_multiplier=roughness_mult
        )
        op = OperatingConditions(
            mass_flow=1.0,
            p_inlet=ic["p_inlet"],
            p_outlet=ic["p_outlet"],
            T_inlet=ic["T_inlet"],
            T_outlet=ic["T_outlet"],
            outlet_trip_pressure=1.0,
        )

        try:
            solve_steady_state(pipeline_config, fluid_config, op, rho_func, friction_func, fixed_mass_flow=False)
            ic["mass_flow"] = float(op.mass_flow)
        except RuntimeError:
            i += 1
            continue

        steady_state_bounds = _get_steady_state_flow_bounds(config.envelope)

        pre_times, pre_vals, pre_trans = generate_history(
            s_rng,
            pattern,
            dyn_hist_dur_hr,
            steady_hold_dur_hr,
            ic["mass_flow"],
            steady_state_bounds,
        )
        pre_sched = {
            "times_hr": pre_times,
            "values": pre_vals,
            "transition_time": pre_trans,
        }

        event = generate_event(
            s_rng,
            family,
            ic["mass_flow"],
            config.envelope,
            total_pre_incident_hr,
            sim_end / 3600.0,
            parameters=config.events.parameters,
        )

        event_sched = event_to_schedule(event, sim_end / 3600.0)
        scenario_meta = getattr(event, "fsm_metadata", None) or {}

        s = Scenario(
            scenario_id=scenario_id,
            seed=s_seed,
            scenario_family=family,
            history_pattern=pattern,
            initial_conditions=ic,
            pre_event_schedule=pre_sched,
            event_schedule=event_sched,
            post_event_schedule=event_sched,
            simulation_start=0.0,
            event_time=total_pre_incident_hr * 3600.0,
            simulation_end=sim_end,
            scenario_class=scenario_class,
            steady_hold_duration=steady_hold_dur_hr * 3600.0,
            dynamic_history_duration=dyn_hist_dur_hr * 3600.0,
            total_pre_incident_duration=total_pre_incident_hr * 3600.0,
            metadata=scenario_meta,
            roughness_multiplier=roughness_mult,
            kc_multiplier=kc_mult,
            inlet_drift_kg_s=drift_val,
        )
        scenarios.append(s)
        accepted_scenarios += 1
        i += 1

    if accepted_scenarios < n_scenarios:
        print(
            f"WARNING: Could only find {accepted_scenarios} physically viable combinations "
            f"out of {n_scenarios * 10} attempts."
        )

    return scenarios


def _cmd_generate_legacy(args) -> None:
    """Legacy Phase-1 generator handler (`--output` / `--n-scenarios`)."""
    start_time = time.time()

    if not args.output:
        raise ValueError("Legacy 'generate' mode requires --output <directory>.")

    config = load_simulation_config(args.config)
    config.save_full_state = args.save_full_state
    validate_simulation_config(config)

    output_dir = Path(args.output)
    if args.overwrite and output_dir.exists():
        import shutil

        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    from .config import _load_yaml_with_includes

    full_yaml_dict = _load_yaml_with_includes(Path(args.config))
    project_root = Path(__file__).parent.parent
    sim_json_path = project_root / full_yaml_dict.get(
        "simulation_config_path", "configs/simulation_config.json"
    )
    with open(sim_json_path, "r", encoding="utf-8") as f:
        sim_data = json.load(f)

    bc_keys = [
        "mass_flow",
        "p_inlet",
        "p_outlet",
        "T_inlet",
        "T_outlet",
        "bc_mode",
        "inlet_times_hr",
        "inlet_abs_values",
        "inlet_transition",
        "outlet_times_hr",
        "outlet_abs_values",
        "outlet_transition",
        "inlet_file",
        "outlet_file",
        "tm_file",
        "ss_file",
        "ss_matching_data",
    ]
    for k in bc_keys:
        sim_data.pop(k, None)

    full_metadata = {
        "generation_time_seconds": None,
        "generator_config": full_yaml_dict,
        "simulator_config": sim_data,
    }

    save_metadata(full_metadata, output_dir)
    config_hash = compute_config_hash(full_metadata)

    manifest = ManifestManager(
        output_dir,
        generator_version="1.0.0",
        simulator_version="PipeTwin_1.0",
        config_hash=config_hash,
    )

    scenarios = _sample_scenarios(config, args.n_scenarios, args.seed, args)

    if args.dry_run:
        print(f"DRY RUN: Sampled {len(scenarios)} scenarios.")
        print("First 3 scenarios:")
        for s in scenarios[:3]:
            print(f"  {s.scenario_id}: {s.scenario_family} | {s.history_pattern}")
        return

    run_parallel(scenarios, config, manifest, output_dir, args.workers)

    generation_time = time.time() - start_time
    print(f"Total generation time: {generation_time:.2f} seconds.")

    full_metadata["generation_time_seconds"] = generation_time
    save_metadata(full_metadata, output_dir)


def _cmd_prepare_ml_legacy(args) -> None:
    """Legacy Phase-2 ML preparation handler (`--dataset` / `--config`)."""
    if not args.dataset:
        raise ValueError("Legacy 'prepare-ml' mode requires --dataset <directory>.")

    print(f"Preparing ML dataset from {args.dataset}...")
    start_time = time.time()
    config = load_ml_prep_config(args.config)
    data_dir = Path(args.dataset)
    output_dir = Path(args.output) if args.output else data_dir / "ml_ready"

    run_prepare_ml(data_dir, output_dir, config, args.seed)
    print(f"ML Preparation complete in {time.time() - start_time:.2f}s")


# ==============================================================================
# SPEC-DG-V4.1 Mode Detection & Orchestrators (§9.2)
# ==============================================================================


def _peek_yaml_top_keys(config_path: Optional[str]) -> set[str]:
    if not config_path:
        return set()
    path = Path(config_path)
    if not path.is_file():
        return set()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return set(raw.keys()) if isinstance(raw, dict) else set()
    except Exception:
        return set()


def _is_v4_generate(args) -> bool:
    if any(
        [
            getattr(args, "campaign_id", None),
            getattr(args, "view_id", None),
            getattr(args, "production", False),
            getattr(args, "seal", False),
            getattr(args, "physics_pool_dir", None),
            getattr(args, "sobol_start", None) is not None,
        ]
    ):
        return True
    if getattr(args, "output", None):
        return False
    keys = _peek_yaml_top_keys(getattr(args, "config", None))
    return bool(keys & {"pool", "engine_v4", "omega_sobol"})


def _is_v4_prepare_ml(args) -> bool:
    if any(
        [
            getattr(args, "view_id", None),
            getattr(args, "projection_tag", None),
            getattr(args, "physics_pool_dir", None),
            getattr(args, "projections_dir", None),
        ]
    ):
        return True
    if getattr(args, "dataset", None):
        return False
    keys = _peek_yaml_top_keys(getattr(args, "config", None))
    return "phase2_projection" in keys


def _summarize_phase1_results(results: Sequence[Any]) -> Dict[str, Any]:
    runtimes: List[float] = []
    baros: List[float] = []
    breaths: List[float] = []
    n_acc = 0
    for rec in results:
        acc = bool(rec.get("accepted", True) if isinstance(rec, dict) else getattr(rec, "accepted", True))
        rt = rec.get("runtime_s", 0.0) if isinstance(rec, dict) else getattr(rec, "runtime_s", 0.0)
        if rt is not None and np.isfinite(float(rt)):
            runtimes.append(float(rt))
        if acc:
            n_acc += 1
            eb = rec.get("eps_baro") if isinstance(rec, dict) else getattr(rec, "eps_baro", None)
            er = rec.get("eps_breath") if isinstance(rec, dict) else getattr(rec, "eps_breath", None)
            if eb is not None and np.isfinite(float(eb)):
                baros.append(float(eb))
            if er is not None and np.isfinite(float(er)):
                breaths.append(float(er))
    n_tot = len(results)
    return {
        "n_candidates": n_tot,
        "n_accepted": n_acc,
        "n_rejected": n_tot - n_acc,
        "acceptance_rate": float(n_acc / n_tot) if n_tot else 0.0,
        "runtime_median_s": float(np.median(runtimes)) if runtimes else None,
        "runtime_mean_s": float(np.mean(runtimes)) if runtimes else None,
        "runtime_p95_s": float(np.percentile(runtimes, 95)) if runtimes else None,
        "eps_baro_median": float(np.median(baros)) if baros else None,
        "eps_baro_max": float(np.max(baros)) if baros else None,
        "eps_breath_max": float(np.max(breaths)) if breaths else None,
    }


def cmd_generate_v4(args) -> Dict[str, Any]:
    """SPEC-DG-V4.1 Phase-1 Physics Pool Generator (`generate`)."""
    from .lineage import (
        B4_INLET_KC_BOUNDS,
        DirtyRepositoryError,
        build_dataset_card,
        get_git_lineage,
        get_package_versions,
        lock_engine_assets,
        write_dataset_card,
    )
    from .ood_generators import generate_ood_packs_from_config
    from .pool_io import (
        get_sobol_cursor,
        is_sealed,
        load_pool_registry,
        seal_campaign,
        update_pool_registry,
        write_campaign_pool,
        write_ood_pack,
        write_view,
    )
    from .runner import run_b4_calibration_reference, run_campaign_parallel
    from .sampling import (
        get_steady_feasibility_solver,
        load_v4_1_config,
        sample_campaign_from_config,
    )

    t_wall_start = time.perf_counter()
    cfg = load_v4_1_config(args.config)
    pool_cfg = cfg.get("pool", {})
    eng_cfg = cfg.get("engine_v4", {})
    qa_cfg = cfg.get("qa_gates", {})

    physics_pool_dir = Path(
        args.physics_pool_dir or pool_cfg.get("physics_pool_dir", "data/physics_pool")
    )
    campaign_id = str(args.campaign_id or pool_cfg.get("campaign_id", "cmp_v4_1"))
    view_id = str(args.view_id or pool_cfg.get("view_id", "pool-v4.1"))
    workers = max(1, int(args.workers))
    production = bool(args.production)
    seal_flag = bool(args.seal)
    master_seed = int(pool_cfg.get("master_seed", 20261204))
    n_nodes = int(eng_cfg.get("n_nodes", 40))
    base_cadence_s = int(eng_cfg.get("base_cadence_s", 900))
    cap_policy = str(eng_cfg.get("capacitance_policy", "inlet"))
    thermal_mode = str(eng_cfg.get("thermal_mode", "pchip_instant"))
    shard_scenarios_per_file = int(pool_cfg.get("shard_scenarios_per_file", 64))

    # 1. Production clean-git enforcement (Pillar A)
    try:
        git_lineage = get_git_lineage(require_clean=production)
    except DirtyRepositoryError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)

    # Guard against overwriting an already-sealed campaign
    campaign_dir = physics_pool_dir / "campaigns" / campaign_id
    if campaign_dir.exists() and is_sealed(campaign_dir):
        print(
            f"[ERROR] Campaign '{campaign_id}' at {campaign_dir} is sealed read-only. "
            "Use a new --campaign-id for additive campaigns.",
            file=sys.stderr,
        )
        sys.exit(2)

    # 2. Content-addressed assets_lock/
    locked_assets = lock_engine_assets(physics_pool_dir)
    pvt_sha256 = locked_assets["pvt_table"]["sha256"]
    engine_git_sha = git_lineage["git_sha"]

    # 3. Pre-flight B4 calibration reference under policy="inlet" (§3.4)
    print(f"[SPEC-DG-V4.1] Running pre-flight B4 calibration reference (policy={cap_policy!r})...")
    b4_ref = run_b4_calibration_reference(use_cache=True)
    kc_inlet = float(b4_ref["k_c_engine_inlet"])
    lo_kc, hi_kc = B4_INLET_KC_BOUNDS
    if not (lo_kc <= kc_inlet <= hi_kc):
        print(
            f"[ERROR] Pre-flight B4 k_c_engine_inlet={kc_inlet:.4f} outside [{lo_kc}, {hi_kc}].",
            file=sys.stderr,
        )
        sys.exit(2)
    print(
        f"  B4 Reference: k_c_inlet={kc_inlet:.4f} (in [{lo_kc}, {hi_kc}]), "
        f"k_c_split={float(b4_ref['k_c_engine_split']):.4f}"
    )

    # 4. Determine monotonic Sobol cursor & sample main + OOD specs
    sampler_key = f"sobol_seed_{master_seed}"
    reg = load_pool_registry(physics_pool_dir)
    existing_cursor = get_sobol_cursor(physics_pool_dir, sampler_key=sampler_key)
    existing_cmp = next(
        (c for c in reg.get("campaigns", []) if c.get("campaign_id") == campaign_id),
        None,
    )
    sobol_start_override = getattr(args, "sobol_start", None)
    if sobol_start_override is not None:
        sobol_start = int(sobol_start_override)
        if sobol_start < 0:
            raise ValueError(f"--sobol-start must be >= 0, got {sobol_start}")
    elif existing_cmp is not None and "sobol_start" in existing_cmp:
        sobol_start = int(existing_cmp["sobol_start"])
    else:
        sobol_start = existing_cursor

    solver = get_steady_feasibility_solver(n_nodes=n_nodes)
    main_specs = sample_campaign_from_config(
        cfg,
        campaign_id_override=campaign_id,
        sobol_cursor=sobol_start,
        solver=solver,
    )
    ood_specs_map = generate_ood_packs_from_config(cfg, solver=solver)

    if args.dry_run:
        print(
            f"DRY RUN (v4.1): campaign={campaign_id}, view={view_id}, "
            f"main_candidates={len(main_specs)} (sobol [{sobol_start}, {sobol_start + len(main_specs)})), "
            f"ood_packs={ {k: len(v) for k, v in ood_specs_map.items()} }"
        )
        return {"dry_run": True, "n_main": len(main_specs)}

    # 5. Execute Phase-1 PDE simulations in parallel
    print(
        f"[SPEC-DG-V4.1] Simulating {len(main_specs)} main Sobol candidates on {workers} worker(s)..."
    )
    t_pde_start = time.perf_counter()
    main_results = run_campaign_parallel(main_specs, workers=workers)
    main_pde_wall_s = time.perf_counter() - t_pde_start
    main_stats = _summarize_phase1_results(main_results)
    print(
        f"  Main campaign complete in {main_pde_wall_s:.2f}s: "
        f"{main_stats['n_accepted']}/{main_stats['n_candidates']} accepted "
        f"({100.0 * main_stats['acceptance_rate']:.2f}%), "
        f"median_run={main_stats['runtime_median_s']:.3f}s"
    )

    # Write main campaign pool
    cfg_resolved = dict(cfg)
    cfg_resolved["pool"] = {
        **pool_cfg,
        "physics_pool_dir": str(physics_pool_dir),
        "campaign_id": campaign_id,
        "view_id": view_id,
        "sobol_start": sobol_start,
        "sobol_end": sobol_start + len(main_specs),
    }

    cmp_write_summary = write_campaign_pool(
        physics_pool_dir,
        campaign_id,
        main_specs,
        main_results,
        engine_git_sha=engine_git_sha,
        pvt_sha256=pvt_sha256,
        config_resolved=cfg_resolved,
        shard_scenarios_per_file=shard_scenarios_per_file,
        cadence_s=base_cadence_s,
        cap_policy=cap_policy,
        n_nodes=n_nodes,
    )

    # 6. Execute and write frozen OOD packs (physically isolated outside campaigns/)
    ood_summaries: Dict[str, Dict[str, Any]] = {}
    for pack_name, ood_specs in ood_specs_map.items():
        print(
            f"[SPEC-DG-V4.1] Simulating OOD pack '{pack_name}' ({len(ood_specs)} scenarios) "
            f"on {workers} worker(s)..."
        )
        t_ood = time.perf_counter()
        ood_results = run_campaign_parallel(ood_specs, workers=workers)
        ood_wall = time.perf_counter() - t_ood
        ood_w = write_ood_pack(
            physics_pool_dir,
            pack_name,
            ood_specs,
            ood_results,
            engine_git_sha=engine_git_sha,
            pvt_sha256=pvt_sha256,
            config_resolved=cfg_resolved,
            shard_scenarios_per_file=shard_scenarios_per_file,
            cadence_s=base_cadence_s,
            cap_policy=cap_policy,
            n_nodes=n_nodes,
        )
        ood_w["wall_s"] = round(ood_wall, 3)
        ood_summaries[pack_name] = ood_w
        print(
            f"  OOD '{pack_name}': {ood_w['n_accepted']}/{ood_w['n_candidates']} accepted in {ood_wall:.2f}s"
        )

    # 7. Update append-only pool_registry.json and write views/<view_id>.json
    new_cursor = max(existing_cursor, sobol_start + len(main_specs))
    campaign_entry = {
        "campaign_id": campaign_id,
        "view_id": view_id,
        "sobol_start": sobol_start,
        "sobol_end": sobol_start + len(main_specs),
        "n_candidates": main_stats["n_candidates"],
        "n_accepted": main_stats["n_accepted"],
        "n_rejected": main_stats["n_rejected"],
        "acceptance_rate": main_stats["acceptance_rate"],
        "pde_wall_s": round(main_pde_wall_s, 3),
        "engine_git_sha": engine_git_sha,
        "pvt_sha256": pvt_sha256,
        "sealed": False,
    }
    update_pool_registry(
        physics_pool_dir,
        campaign_entry=campaign_entry,
        asset_entries=locked_assets,
        sobol_cursor=new_cursor,
        sampler_key=sampler_key,
    )
    for pack_name, ood_w in ood_summaries.items():
        update_pool_registry(
            physics_pool_dir,
            ood_entry={
                "pack_name": pack_name,
                "n_candidates": ood_w["n_candidates"],
                "n_accepted": ood_w["n_accepted"],
                "n_rejected": ood_w["n_rejected"],
                "acceptance_rate": ood_w["acceptance_rate"],
                "engine_git_sha": engine_git_sha,
                "pvt_sha256": pvt_sha256,
            },
        )

    view_path = write_view(
        physics_pool_dir,
        view_id,
        campaigns=[campaign_id],
        ood_packs=sorted(ood_summaries.keys()),
        metadata={
            "spec_version": "SPEC-DG-V4.1",
            "production_mode": production,
            "engine_git_sha": engine_git_sha,
            "pvt_sha256": pvt_sha256,
        },
    )

    # 8. Write cryptographic dataset_card.json (Pillar A)
    total_wall_s = time.perf_counter() - t_wall_start
    card = build_dataset_card(
        campaign_id=campaign_id,
        view_id=view_id,
        physics_pool_dir=physics_pool_dir,
        assets_lock=locked_assets,
        b4_reference=b4_ref,
        git_lineage=git_lineage,
        package_versions=get_package_versions(),
        production_mode=production,
        physics_contract={
            "n_nodes": n_nodes,
            "base_cadence_s": base_cadence_s,
            "capacitance_policy": cap_policy,
            "thermal_mode": thermal_mode,
            "total_duration_h": float(eng_cfg.get("total_duration_h", 240.0)),
            "steady_prefix_h": float(eng_cfg.get("steady_prefix_h", 48.0)),
            "m_nom_tonnes": float(eng_cfg.get("m_nom_tonnes", 26777.2)),
            "recovery_ratio": float(eng_cfg.get("recovery_ratio", 0.95)),
        },
        campaign_summary={
            "sobol_start": sobol_start,
            "sobol_end": sobol_start + len(main_specs),
            "main_pde_wall_s": round(main_pde_wall_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "workers": workers,
            "main": main_stats,
            "ood_packs": {
                k: {
                    "n_candidates": v["n_candidates"],
                    "n_accepted": v["n_accepted"],
                    "n_rejected": v["n_rejected"],
                }
                for k, v in ood_summaries.items()
            },
        },
    )
    card_path = write_dataset_card(card, campaign_dir / "dataset_card.json")

    # 9. Optional post-QA campaign sealing (chmod -R a-w)
    if seal_flag:
        from .qa_audit import (
            audit_gate_a1_rejection_bias,
            audit_pillar_a_lineage,
            audit_pillar_b_phase1_physics,
        )
        from .pool_io import resolve_view

        print(f"[SPEC-DG-V4.1] Running Phase-1 QA verification prior to sealing '{campaign_id}'...")
        pa_res = audit_pillar_a_lineage(physics_pool_dir, view_id, production_mode=production)
        view_obj = resolve_view(physics_pool_dir, view_id)
        a1_res = audit_gate_a1_rejection_bias(
            view_obj.manifest_df,
            view_obj.rejection_df,
            min_overall_acceptance=float(qa_cfg.get("min_overall_acceptance", 0.92)),
            min_cell_acceptance=float(qa_cfg.get("min_cell_acceptance", 0.80)),
        )
        b_res = audit_pillar_b_phase1_physics(
            physics_pool_dir,
            view_id,
            thresholds=qa_cfg,
            k_c_engine_inlet_ref=kc_inlet,
        )
        qa_ok = (
            pa_res["passed"]
            and a1_res["passed"]
            and b_res["gate_b1"]["passed"]
            and b_res["gate_b2"]["passed"]
            and b_res["gate_b3"]["passed"]
        )
        card["qa_summary"] = {
            "phase1_qa_passed": qa_ok,
            "pillar_a_lineage_passed": pa_res["passed"],
            "gate_a1_passed": a1_res["passed"],
            "gate_b1_passed": b_res["gate_b1"]["passed"],
            "gate_b2_passed": b_res["gate_b2"]["passed"],
            "gate_b3_passed": b_res["gate_b3"]["passed"],
            "sealed": qa_ok,
        }
        write_dataset_card(card, card_path)
        if not qa_ok:
            print(
                f"[ERROR] Phase-1 QA failed; refusing to seal campaign '{campaign_id}'.",
                file=sys.stderr,
            )
            sys.exit(2)
        seal_campaign(campaign_dir)
        campaign_entry["sealed"] = True
        update_pool_registry(physics_pool_dir, campaign_entry=campaign_entry)
        print(f"  Sealed campaign directory read-only: {campaign_dir}")

    print(
        f"[SPEC-DG-V4.1] Phase-1 generate complete in {total_wall_s:.2f}s | "
        f"view={view_path} | dataset_card={card_path}"
    )
    return {
        "campaign_dir": str(campaign_dir),
        "view_path": str(view_path),
        "dataset_card_path": str(card_path),
        "campaign_summary": cmp_write_summary,
        "ood_summaries": ood_summaries,
        "total_wall_s": total_wall_s,
    }


def cmd_prepare_ml_v4(args) -> Dict[str, Any]:
    """SPEC-DG-V4.1 Phase-2 Projection Compiler (`prepare-ml`)."""
    from .prepare_ml import compile_projection

    if not args.view_id or not args.projection_tag:
        raise ValueError(
            "v4.1 'prepare-ml' requires --view-id <id> and --projection-tag <tag>."
        )

    print(
        f"[SPEC-DG-V4.1] Compiling projection view={args.view_id!r}, "
        f"tag={args.projection_tag!r} (0 PDE re-runs)..."
    )
    res = compile_projection(
        args.config,
        view_id=args.view_id,
        projection_tag=args.projection_tag,
        physics_pool_dir=args.physics_pool_dir,
        projections_dir=args.projections_dir,
    )
    card = res["prepare_card"]
    perf = card.get("performance", {})
    counts = card.get("counts", {})
    print(
        f"[SPEC-DG-V4.1] Projection ready at {res['projection_dir']} | "
        f"scenarios={counts.get('n_scenarios_total', 0)}, "
        f"windows={counts.get('n_windows_total', 0)}, "
        f"wall={perf.get('compile_wall_s', 0.0):.2f}s "
        f"({perf.get('compile_s_per_1000_scenarios', 0.0):.2f}s / 1000 scenarios)"
    )
    return res


def cmd_audit(args) -> Dict[str, Any]:
    """SPEC-DG-V4.1 DNV / ISO/IEC 5259-2:2024 Gate A/B/C/D Audit (`audit`)."""
    from .qa_audit import run_full_audit

    physics_pool_dir = args.physics_pool_dir or "data/physics_pool"
    projections_dir = args.projections_dir or "data/projections"

    print(
        f"[SPEC-DG-V4.1] Auditing view={args.view_id!r}, projection_tag={args.projection_tag!r} "
        f"(smoke_dataloader={bool(args.smoke_dataloader)}, "
        f"verify_steady_branch_grad={bool(args.verify_steady_branch_grad)}, "
        f"production={bool(args.production)})..."
    )
    report, exit_code = run_full_audit(
        view_id=args.view_id,
        projection_tag=args.projection_tag,
        physics_pool_dir=physics_pool_dir,
        projections_dir=projections_dir,
        smoke_dataloader=bool(args.smoke_dataloader),
        verify_steady_branch_grad=bool(args.verify_steady_branch_grad),
        production_mode=bool(args.production),
        n_mhe_audit_scenarios=int(args.n_mhe_scenarios),
    )

    print("=" * 72)
    print(f" SPEC-DG-V4.1 QA AUDIT SUMMARY ({report['standard']})")
    print("=" * 72)
    for m in report["iso_5259_2_metrics"]:
        tag = "PASS" if m["passed"] else "FAIL"
        print(f"  [{tag}] {m['metric_id']} ({m['gate']}): {m['value']}")
        if not m["passed"] and m.get("detail"):
            print(f"         -> {m['detail']}")
    print("=" * 72)
    print(
        f" RESULT: {'PASSED' if report['overall_passed'] else 'FAILED'} "
        f"(exit_code={exit_code}, wall={report['audit_wall_s']:.2f}s) | "
        f"report={report['qa_report_path']}"
    )
    print("=" * 72)

    if exit_code != 0:
        sys.exit(exit_code)
    return report


# ==============================================================================
# Top-Level Subcommand Dispatchers
# ==============================================================================


def cmd_generate(args):
    """Route 'generate' cleanly between SPEC-DG-V4.1 and legacy Phase-1 modes."""
    if _is_v4_generate(args):
        return cmd_generate_v4(args)
    return _cmd_generate_legacy(args)


def cmd_prepare_ml(args):
    """Route 'prepare-ml' cleanly between SPEC-DG-V4.1 and legacy Phase-2 modes."""
    if _is_v4_prepare_ml(args):
        return cmd_prepare_ml_v4(args)
    return _cmd_prepare_ml_legacy(args)


def cmd_coverage(args):
    """Handler for legacy 'coverage' command: Outputs statistical distribution of dataset."""
    output_dir = Path(args.dataset)
    manifest = ManifestManager(output_dir)
    report = compute_coverage_report(manifest)

    save_coverage_report(report, output_dir / "metadata" / "coverage.json")
    print("Coverage report generated:")
    import pprint

    pprint.pprint(report)


def cmd_validate(args):
    """Handler for legacy 'validate' command: Checks dataset physical integrity."""
    output_dir = Path(args.dataset)
    manifest = ManifestManager(output_dir)
    df = manifest._load()
    print(f"Validating dataset at {args.dataset}...")
    print(f"Total scenarios in manifest: {len(df)}")
    print(f"Accepted: {len(df[df['status'] == 'ACCEPTED'])}")
    print(f"Rejected: {len(df[df['status'] == 'REJECTED'])}")

    missing_files = 0
    for p in df["output_path"]:
        path = Path(p)
        if not path.is_absolute():
            path = output_dir / path
        if not path.exists():
            missing_files += 1

    print(f"Missing parquet files: {missing_files}")
    if missing_files == 0:
        print("Dataset validation passed!")


def build_parser() -> argparse.ArgumentParser:
    """Build the unified CLI parser supporting both SPEC-DG-V4.1 and legacy invocations."""
    parser = argparse.ArgumentParser(
        description="PipeTwin-450 Synthetic Data Generation Factory & Physics Pool CLI (v4.1 + Legacy)"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # ---- generate ----
    parser_gen = subparsers.add_parser("generate", help="Generate Phase-1 Physics Pool (v4.1) or legacy dataset")
    parser_gen.add_argument("--config", type=str, required=True, help="Path to config YAML")
    # v4.1 flags
    parser_gen.add_argument("--campaign-id", type=str, default=None, help="[v4.1] Campaign identifier")
    parser_gen.add_argument("--view-id", type=str, default=None, help="[v4.1] Declarative pool view identifier")
    parser_gen.add_argument("--physics-pool-dir", type=str, default=None, help="[v4.1] Override physics_pool root directory")
    parser_gen.add_argument("--sobol-start", type=int, default=None, help="[v4.1] Explicit starting Sobol index offset (overrides registry cursor)")
    parser_gen.add_argument("--production", action="store_true", help="[v4.1] Enforce production clean-git lineage gate")
    parser_gen.add_argument("--seal", action="store_true", help="[v4.1] Seal campaign directory read-only post-QA")
    # Legacy flags (preserved verbatim for backward compatibility)
    parser_gen.add_argument("--output", type=str, default=None, help="[Legacy] Output directory")
    parser_gen.add_argument("--n-scenarios", type=int, default=100, help="[Legacy] Number of scenarios")
    parser_gen.add_argument("--seed", type=int, default=42, help="[Legacy] Master random seed")
    parser_gen.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    parser_gen.add_argument("--dry-run", action="store_true", help="Sample scenarios without simulating")
    parser_gen.add_argument("--resume", action="store_true", help="[Legacy] Resume from existing manifest")
    parser_gen.add_argument("--scenario-family", type=str, help="[Legacy] Filter to specific family")
    parser_gen.add_argument("--max-failures", type=int, default=0, help="[Legacy] Abort if failures exceed this number")
    parser_gen.add_argument("--overwrite", action="store_true", help="[Legacy] Overwrite existing dataset directory")
    parser_gen.add_argument("--scenario-file", type=str, help="[Legacy] Load scenarios from YAML")
    parser_gen.add_argument("--save-full-state", action="store_true", help="[Legacy] Save full simulator state")

    # ---- prepare-ml ----
    parser_prep = subparsers.add_parser("prepare-ml", help="Compile Phase-2 ML projection (v4.1) or legacy ML dataset")
    parser_prep.add_argument("--config", type=str, required=True, help="Path to Phase-2 config YAML")
    # v4.1 flags
    parser_prep.add_argument("--view-id", type=str, default=None, help="[v4.1] Physics Pool view identifier")
    parser_prep.add_argument("--projection-tag", type=str, default=None, help="[v4.1] Projection tag name")
    parser_prep.add_argument("--physics-pool-dir", type=str, default=None, help="[v4.1] Override physics_pool root directory")
    parser_prep.add_argument("--projections-dir", type=str, default=None, help="[v4.1] Override projections root directory")
    # Legacy flags (preserved verbatim)
    parser_prep.add_argument("--dataset", type=str, default=None, help="[Legacy] Path to raw simulation dataset directory")
    parser_prep.add_argument("--output", type=str, default=None, help="[Legacy] Output directory (defaults to dataset/ml_ready)")
    parser_prep.add_argument("--seed", type=int, default=42, help="[Legacy] Random seed for splitting")

    # ---- audit (SPEC-DG-V4.1) ----
    parser_audit = subparsers.add_parser(
        "audit",
        help="[v4.1] Run DNV / ISO/IEC 5259-2:2024 Gate A/B/C/D audit (exits 2 on hard-gate failure)",
    )
    parser_audit.add_argument("--view-id", type=str, required=True, help="Physics Pool view identifier")
    parser_audit.add_argument("--projection-tag", type=str, required=True, help="Phase-2 projection tag name")
    parser_audit.add_argument("--physics-pool-dir", type=str, default=None, help="Physics Pool root directory (default: data/physics_pool)")
    parser_audit.add_argument("--projections-dir", type=str, default=None, help="Projections root directory (default: data/projections)")
    parser_audit.add_argument("--smoke-dataloader", action="store_true", help="Run Gate D PyTorch DataLoader throughput benchmark (>=2000 win/s, 4 workers)")
    parser_audit.add_argument("--verify-steady-branch-grad", action="store_true", help="Run Gate D TorchPVTTable m0_eos parity & steady-branch autograd check")
    parser_audit.add_argument("--production", action="store_true", help="Enforce strict production clean-git lineage gate")
    parser_audit.add_argument("--n-mhe-scenarios", type=int, default=16, help="Number of stratified scenarios for Gate B.4 MHE FD conditioning check")

    # ---- coverage (legacy) ----
    parser_cov = subparsers.add_parser("coverage", help="[Legacy] Generate coverage report")
    parser_cov.add_argument("--dataset", type=str, required=True, help="Dataset directory")

    # ---- validate (legacy) ----
    parser_val = subparsers.add_parser("validate", help="[Legacy] Validate dataset integrity")
    parser_val.add_argument("--dataset", type=str, required=True, help="Dataset directory")

    return parser


def main(argv: Optional[Sequence[str]] = None):
    """Main CLI router mapping terminal arguments to internal functions."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        cmd_generate(args)
    elif args.command == "prepare-ml":
        cmd_prepare_ml(args)
    elif args.command == "audit":
        cmd_audit(args)
    elif args.command == "coverage":
        cmd_coverage(args)
    elif args.command == "validate":
        cmd_validate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

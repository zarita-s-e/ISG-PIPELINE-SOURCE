#!/usr/bin/env python3
"""
Comprehensive QA analysis for INLET-OUTLET synthetic training dataset.
Performs structural, numerical, physical, temporal, diversity,
mass-balance, and baseline-difficulty checks on generated data.

Usage:
  python -m data_generation.qa_analysis --dataset data/full_dataset_run_1000/
"""

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# Physical validity bounds
PRESSURE_MIN_PA = 1_000_000.0
PRESSURE_MAX_PA = 10_000_000.0
FLOW_MIN_KG_S = -50.0
FLOW_MAX_KG_S = 500.0
LINEPACK_MIN_KG = 5_000_000.0
LINEPACK_MAX_KG = 50_000_000.0

EXPECTED_COLUMNS = [
    "time_s",
    "inlet_pressure_Pa",
    "inlet_flow_kg_s",
    "inlet_temperature_K",
    "outlet_pressure_Pa",
    "outlet_flow_kg_s",
    "outlet_temperature_K",
    "linepack_kg",
]

STEADY_STATE_PRESSURE_STD_MAX_PA = 50_000.0
STEADY_STATE_FLOW_STD_MAX_KG_S = 0.5
STEADY_STATE_WINDOW_S = 1800.0
MASS_BALANCE_MAX_RELATIVE_ERROR = 0.05
MAX_PRESSURE_JUMP_PA = 500_000.0


class CheckResult:
    def __init__(self, name, passed, severity="P2", count=0, details="", data=None):
        self.name = name
        self.passed = passed
        self.severity = severity
        self.count = count
        self.details = details
        self.data = data

    def to_dict(self):
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "count": self.count,
            "details": self.details,
        }


def load_manifest(dataset_dir):
    path = dataset_dir / "manifest.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return pd.read_parquet(path, engine="fastparquet")


def load_trajectory(path, dataset_dir):
    if not path.is_absolute():
        if not path.exists():
            path = dataset_dir / path
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path, engine="fastparquet")
    except Exception as e:
        print(f"  WARNING: Failed to load {path}: {e}")
        return None


def load_all_trajectories(manifest, dataset_dir, max_load=None):
    accepted = manifest[manifest["status"] == "ACCEPTED"]
    if max_load:
        accepted = accepted.head(max_load)
    trajectories = {}
    for _, row in accepted.iterrows():
        df = load_trajectory(Path(row["output_path"]), dataset_dir)
        if df is not None:
            trajectories[row["scenario_id"]] = df
    return trajectories


# ── Structural ──────────────────────────────────────────────────────────────


def check_manifest_integrity(manifest):
    results = []
    required = ["scenario_id", "status", "output_path", "scenario_family", "seed"]
    missing = [c for c in required if c not in manifest.columns]
    results.append(
        CheckResult(
            "manifest_schema",
            len(missing) == 0,
            "P0",
            count=len(missing),
            details=f"Missing: {missing}" if missing else "OK",
        )
    )
    n_u = manifest["scenario_id"].nunique()
    results.append(
        CheckResult(
            "unique_scenario_ids",
            n_u == len(manifest),
            "P0",
            count=len(manifest) - n_u,
            details=f"{n_u}/{len(manifest)} unique",
        )
    )
    accepted = manifest[manifest["status"] == "ACCEPTED"]
    if "split" in accepted.columns:
        bad = accepted[~accepted["split"].isin({"train", "validation", "test"})]
        results.append(
            CheckResult(
                "valid_splits",
                len(bad) == 0,
                "P0",
                count=len(bad),
                details="OK" if len(bad) == 0 else str(bad["split"].unique()),
            )
        )
    return results


def check_file_existence(manifest, dataset_dir):
    accepted = manifest[manifest["status"] == "ACCEPTED"]
    missing = 0
    for p in accepted["output_path"]:
        path = Path(p)
        if not path.is_absolute():
            if not path.exists():
                path = dataset_dir / path
        if not path.exists():
            missing += 1
    return CheckResult(
        "file_existence",
        missing == 0,
        "P0",
        count=missing,
        details=f"{missing} missing files",
    )


def check_schema_consistency(trajectories):
    bad = [
        (s, [c for c in EXPECTED_COLUMNS if c not in df.columns])
        for s, df in trajectories.items()
        if any(c not in df.columns for c in EXPECTED_COLUMNS)
    ]
    return CheckResult(
        "schema_consistency",
        len(bad) == 0,
        "P0",
        count=len(bad),
        details=f"{len(bad)} schema issues" if bad else f"All {len(trajectories)} OK",
    )


# ── Numerical ───────────────────────────────────────────────────────────────


def check_nan_inf(trajectories):
    nan_s, inf_s = [], []
    for sid, df in trajectories.items():
        nc = df.select_dtypes(include=[np.number]).columns
        if df[nc].isna().any().any():
            nan_s.append(sid)
        if np.isinf(df[nc].values).any():
            inf_s.append(sid)
    return (
        CheckResult(
            "no_nan",
            len(nan_s) == 0,
            "P0",
            count=len(nan_s),
            details=f"{len(nan_s)} with NaN",
        ),
        CheckResult(
            "no_inf",
            len(inf_s) == 0,
            "P0",
            count=len(inf_s),
            details=f"{len(inf_s)} with Inf",
        ),
    )


def check_pressure_range(trajectories):
    v = [
        (s, c, df[c].min(), df[c].max())
        for s, df in trajectories.items()
        for c in ["inlet_pressure_Pa", "outlet_pressure_Pa"]
        if c in df.columns
        if df[c].min() < PRESSURE_MIN_PA or df[c].max() > PRESSURE_MAX_PA
    ]
    return CheckResult(
        "pressure_range",
        len(v) == 0,
        "P1",
        count=len(v),
        details=f"{len(v)} violations",
    )


def check_flow_range(trajectories):
    v = [
        (s, c)
        for s, df in trajectories.items()
        for c in ["inlet_flow_kg_s", "outlet_flow_kg_s"]
        if c in df.columns
        if df[c].min() < FLOW_MIN_KG_S or df[c].max() > FLOW_MAX_KG_S
    ]
    return CheckResult(
        "flow_range", len(v) == 0, "P1", count=len(v), details=f"{len(v)} violations"
    )


def check_linepack(trajectories):
    v = [
        s
        for s, df in trajectories.items()
        if "linepack_kg" in df.columns
        if df["linepack_kg"].min() < 0
        or df["linepack_kg"].max() > LINEPACK_MAX_KG
        or df["linepack_kg"].isna().any()
    ]
    return CheckResult(
        "linepack_valid", len(v) == 0, "P0", count=len(v), details=f"{len(v)} issues"
    )


# ── Temporal ────────────────────────────────────────────────────────────────


def check_time_monotonic(trajectories):
    v = [
        s
        for s, df in trajectories.items()
        if "time_s" in df.columns
        if np.any(np.diff(df["time_s"].values) <= 0)
    ]
    return CheckResult(
        "time_monotonic",
        len(v) == 0,
        "P0",
        count=len(v),
        details=f"{len(v)} non-monotonic",
    )


def check_pressure_jumps(trajectories):
    v = []
    for s, df in trajectories.items():
        for c in ["inlet_pressure_Pa", "outlet_pressure_Pa"]:
            if c in df.columns:
                mx = np.abs(np.diff(df[c].values)).max()
                if mx > MAX_PRESSURE_JUMP_PA:
                    v.append((s, c, mx))
    return CheckResult(
        "pressure_jumps",
        len(v) == 0,
        "P1",
        count=len(v),
        details=f"{len(v)} jumps >{MAX_PRESSURE_JUMP_PA/1e5:.0f} bar",
    )


# ── Physical ───────────────────────────────────────────────────────────────


def check_steady_state(trajectories):
    v = []
    for sid, df in trajectories.items():
        if "time_s" not in df.columns:
            continue
        w = df[df["time_s"] <= STEADY_STATE_WINDOW_S]
        if len(w) < 2:
            v.append((sid, "no_warmup_data"))
            continue
        for col, thr in [
            ("inlet_pressure_Pa", STEADY_STATE_PRESSURE_STD_MAX_PA),
            ("outlet_pressure_Pa", STEADY_STATE_PRESSURE_STD_MAX_PA),
            ("inlet_flow_kg_s", STEADY_STATE_FLOW_STD_MAX_KG_S),
            ("outlet_flow_kg_s", STEADY_STATE_FLOW_STD_MAX_KG_S),
        ]:
            if col in w.columns and w[col].std() > thr:
                v.append((sid, col, w[col].std()))
    return CheckResult(
        "steady_state",
        len(v) == 0,
        "P1",
        count=len(v),
        details=f"{len(v)} warmup stability issues",
    )


def check_mass_balance(trajectories):
    violations, residuals = [], []
    for sid, df in trajectories.items():
        req = ["linepack_kg", "inlet_flow_kg_s", "outlet_flow_kg_s", "time_s"]
        if not all(c in df.columns for c in req):
            continue
        t = df["time_s"].values
        lp = df["linepack_kg"].values
        nf = df["inlet_flow_kg_s"].values - df["outlet_flow_kg_s"].values
        d_stored = lp[-1] - lp[0]
        dt = np.diff(t)
        d_flow = np.sum(0.5 * (nf[:-1] + nf[1:]) * dt)
        residual = abs(d_stored - d_flow)
        ref = max(abs(d_stored), abs(d_flow), 1.0)
        rel = residual / ref
        residuals.append(rel)
        if rel > MASS_BALANCE_MAX_RELATIVE_ERROR:
            violations.append((sid, rel))

    stats = {}
    if residuals:
        a = np.array(residuals)
        stats = {
            "mean": float(a.mean()),
            "max": float(a.max()),
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "n_violations": len(violations),
            "n_checked": len(residuals),
        }
    return (
        CheckResult(
            "mass_balance",
            len(violations) == 0,
            "P1",
            count=len(violations),
            details=f"{len(violations)}/{len(residuals)} exceed {MASS_BALANCE_MAX_RELATIVE_ERROR*100:.0f}%. "
            f"Mean={stats.get('mean',0)*100:.2f}%, Max={stats.get('max',0)*100:.2f}%",
            data=stats,
        ),
        stats,
    )


def check_cross_var(trajectories):
    issues = []
    for sid, df in trajectories.items():
        if len(df) < 2:
            continue
        if "inlet_pressure_Pa" in df.columns and "outlet_pressure_Pa" in df.columns:
            rev = (df["inlet_pressure_Pa"] < df["outlet_pressure_Pa"] - 100_000).mean()
            if rev > 0.1:
                issues.append((sid, f"reverse_P_gradient_{rev*100:.0f}pct"))
    return CheckResult(
        "cross_variable",
        len(issues) == 0,
        "P2",
        count=len(issues),
        details=f"{len(issues)} cross-variable issues" if issues else "OK",
    )


# ── Split Leakage ──────────────────────────────────────────────────────────


def check_split_leakage(manifest):
    a = manifest[manifest["status"] == "ACCEPTED"]
    if "split" not in a.columns:
        return CheckResult(
            "no_split_leakage", True, "P0", count=0, details="OK (no split column)"
        )
    multi = a.groupby("scenario_id")["split"].nunique()
    bad = multi[multi > 1]
    return CheckResult(
        "no_split_leakage",
        len(bad) == 0,
        "P0",
        count=len(bad),
        details=f"{len(bad)} scenarios in multiple splits" if len(bad) else "OK",
    )


def check_normalization(dataset_dir):
    p = dataset_dir / "metadata" / "normalization.json"
    if not p.exists():
        return CheckResult(
            "normalization_exists", False, "P1", details="normalization.json not found"
        )
    try:
        with open(p) as f:
            s = json.load(f)
        return CheckResult(
            "normalization_exists",
            bool(s),
            "P1",
            details=f"Stats for {len(s)} columns" if s else "Empty file",
        )
    except Exception as e:
        return CheckResult("normalization_exists", False, "P1", details=str(e))


# ── Window Integrity ───────────────────────────────────────────────────────


def check_windows(dataset_dir, manifest):
    issues, checked = [], 0
    for split in ["train", "validation", "test"]:
        wd = dataset_dir / split / "windows"
        if not wd.exists():
            continue  # Don't error if split just wasn't generated
        for wf in list(wd.glob("*.parquet"))[:3]:
            try:
                wdf = pd.read_parquet(wf)
                checked += 1
                if "partition" not in wdf.columns:
                    issues.append(f"{wf.name}: no partition col")
                    continue
                parts = set(wdf["partition"].unique())
                exp = {"history", "future_prescribed_inputs", "future_responses"}
                miss = exp - parts
                if miss:
                    issues.append(f"{wf.name}: missing {miss}")
                if "window_id" in wdf.columns and "time_s" in wdf.columns:
                    for wid in list(wdf["window_id"].unique())[:2]:
                        w = wdf[wdf["window_id"] == wid]
                        h = w[w["partition"] == "history"]
                        fut = w[w["partition"] == "future_responses"]
                        if len(h) > 0 and len(fut) > 0:
                            if h["time_s"].max() >= fut["time_s"].min():
                                issues.append(f"{wf.name} w{wid}: TEMPORAL LEAKAGE")
            except Exception as e:
                issues.append(f"{wf.name}: {e}")
    return CheckResult(
        "window_integrity",
        len(issues) == 0,
        "P0",
        count=len(issues),
        details=f"Checked {checked}. " + ("; ".join(issues[:5]) if issues else "OK"),
    )


# ── Diversity ──────────────────────────────────────────────────────────────


def analyze_diversity(manifest, trajectories):
    a = manifest[manifest["status"] == "ACCEPTED"]
    d = {}
    if "scenario_family" in a.columns:
        d["event_families"] = a["scenario_family"].value_counts().to_dict()
    if "history_pattern" in a.columns:
        d["history_patterns"] = a["history_pattern"].value_counts().to_dict()
    if "split" in a.columns:
        d["splits"] = a["split"].value_counts().to_dict()
        if "scenario_family" in a.columns:
            d["family_per_split"] = {
                sp: a[a["split"] == sp]["scenario_family"].value_counts().to_dict()
                for sp in ["train", "validation", "test"]
            }
    else:
        d["splits"] = {}
    # Operating point stats
    ips, fk, fh = [], [], []
    for df in trajectories.values():
        if len(df) > 0:
            ips.append(df["inlet_pressure_Pa"].iloc[0] / 1e5)
            fk.append(df["inlet_flow_kg_s"].iloc[0])
            fh.append(df["outlet_flow_kg_s"].iloc[0])
    for name, arr in [("init_P_bar", ips), ("init_Qinlet", fk), ("init_Qoutlet", fh)]:
        if arr:
            a2 = np.array(arr)
            d[name] = {
                "min": float(a2.min()),
                "max": float(a2.max()),
                "mean": float(a2.mean()),
                "std": float(a2.std()),
            }
    return d


# ── Balance ────────────────────────────────────────────────────────────────


def analyze_balance(trajectories):
    total, steady, trans = 0, 0, 0
    for df in trajectories.values():
        if "inlet_pressure_Pa" not in df.columns or len(df) < 3:
            continue
        total += len(df)
        dp = np.abs(np.gradient(df["inlet_pressure_Pa"].values))
        s = int((dp < 1000.0).sum())
        steady += s
        trans += len(df) - s
    frac = steady / max(total, 1)
    return {
        "total": total,
        "steady": steady,
        "transient": trans,
        "steady_frac": frac,
        "warning_imbalanced": frac > 0.95,
    }


# ── Baseline Difficulty ────────────────────────────────────────────────────


def analyze_baseline(trajectories, horizon=360):
    pe, lpe = [], []
    for df in trajectories.values():
        if len(df) < horizon + 10:
            continue
        for i in range(10, len(df) - horizon, max(1, horizon)):
            for c in ["inlet_pressure_Pa", "outlet_pressure_Pa"]:
                if c not in df.columns:
                    continue
                last = df[c].iloc[i]
                fut = df[c].iloc[i + 1 : i + horizon + 1].values
                if len(fut) < horizon:
                    continue
                pe.append(np.mean(np.abs(fut - last)))
            if "linepack_kg" in df.columns:
                last = df["linepack_kg"].iloc[i]
                fut = df["linepack_kg"].iloc[i + 1 : i + horizon + 1].values
                if len(fut) >= horizon:
                    lpe.append(np.mean(np.abs(fut - last)))
    r = {}
    if pe:
        a = np.array(pe)
        r["pressure_persistence_MAE_bar"] = float(a.mean() / 1e5)
        r["pressure_persistence_p95_bar"] = float(np.percentile(a, 95) / 1e5)
    if lpe:
        a = np.array(lpe)
        r["linepack_persistence_MAE_tonnes"] = float(a.mean() / 1000)
        r["linepack_persistence_p95_tonnes"] = float(np.percentile(a, 95) / 1000)
    return r


# ── Statistics ─────────────────────────────────────────────────────────────


def compute_stats(trajectories):
    cols = [
        "inlet_pressure_Pa",
        "outlet_pressure_Pa",
        "inlet_flow_kg_s",
        "outlet_flow_kg_s",
        "inlet_temperature_K",
        "outlet_temperature_K",
        "linepack_kg",
    ]
    stats = {}
    for col in cols:
        vals = np.concatenate(
            [
                df[col].dropna().values
                for df in trajectories.values()
                if col in df.columns
            ]
        )
        if len(vals):
            stats[col] = {
                "min": float(vals.min()),
                "max": float(vals.max()),
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "p05": float(np.percentile(vals, 5)),
                "p95": float(np.percentile(vals, 95)),
            }
    return stats


# ── Main Runner ────────────────────────────────────────────────────────────


def run_qa(dataset_dir, max_load=None):
    print(f"{'='*70}")
    print(f"QA ANALYSIS: {dataset_dir}")
    print(f"{'='*70}")

    results = {
        "dataset_path": str(dataset_dir),
        "checks": {},
        "warnings": [],
        "failures": [],
    }
    checks = []

    # 1. Manifest
    print("\n[1/10] Loading manifest...")
    manifest = load_manifest(dataset_dir)
    acc = manifest[manifest["status"] == "ACCEPTED"]
    rej = manifest[manifest["status"] == "REJECTED"]
    print(f"  Total: {len(manifest)}, Accepted: {len(acc)}, Rejected: {len(rej)}")
    results["scenario_count"] = len(manifest)
    results["accepted"] = len(acc)
    results["rejected"] = len(rej)
    if len(rej) > 0 and "reason" in manifest.columns:
        results["reject_reasons"] = rej["reason"].value_counts().head(10).to_dict()

    # 2. Structural
    print("\n[2/10] Structural checks...")
    checks.extend(check_manifest_integrity(manifest))
    checks.append(check_file_existence(manifest, dataset_dir))

    # 3. Load trajectories
    print(f"\n[3/10] Loading trajectories...")
    trajectories = load_all_trajectories(manifest, dataset_dir, max_load)
    print(f"  Loaded {len(trajectories)}")
    results["loaded"] = len(trajectories)
    if not trajectories:
        results["status"] = "FATAL"
        return results

    # 4. Schema + numerical
    print("\n[4/10] Schema & numerical...")
    checks.append(check_schema_consistency(trajectories))
    n, i = check_nan_inf(trajectories)
    checks.extend([n, i])
    checks.append(check_pressure_range(trajectories))
    checks.append(check_flow_range(trajectories))
    checks.append(check_linepack(trajectories))

    # 5. Temporal
    print("\n[5/10] Temporal...")
    checks.append(check_time_monotonic(trajectories))
    checks.append(check_pressure_jumps(trajectories))

    # 6. Physical
    print("\n[6/10] Physical validity...")
    checks.append(check_steady_state(trajectories))
    mb, mb_stats = check_mass_balance(trajectories)
    checks.append(mb)
    results["mass_balance"] = mb_stats
    checks.append(check_cross_var(trajectories))

    # 7. Duplicates
    print("\n[7/10] Duplicates...")
    a = manifest[manifest["status"] == "ACCEPTED"]
    seed_dups = len(a) - a["seed"].nunique() if "seed" in a.columns else 0
    checks.append(
        CheckResult(
            "no_seed_dups",
            seed_dups == 0,
            "P2",
            count=seed_dups,
            details=f"{seed_dups} seed duplicates",
        )
    )

    # 8. Leakage
    print("\n[8/10] Leakage...")
    checks.append(check_split_leakage(manifest))
    checks.append(check_normalization(dataset_dir))
    checks.append(check_windows(dataset_dir, manifest))

    # 9. Diversity + balance
    print("\n[9/10] Diversity & balance...")
    results["diversity"] = analyze_diversity(manifest, trajectories)
    results["balance"] = analyze_balance(trajectories)
    results["statistics"] = compute_stats(trajectories)

    # 10. Baseline difficulty
    print("\n[10/10] Baseline difficulty...")
    results["baseline"] = analyze_baseline(trajectories)

    # Print all check results
    print(f"\n{'─'*70}")
    print("CHECK RESULTS:")
    print(f"{'─'*70}")
    for c in checks:
        sym = "✓" if c.passed else "✗"
        print(f"  {sym} [{c.severity}] {c.name}: {c.details}")
        results["checks"][c.name] = c.to_dict()
        if not c.passed:
            e = {"check": c.name, "severity": c.severity, "details": c.details}
            if c.severity in ("P0", "P1"):
                results["failures"].append(e)
            else:
                results["warnings"].append(e)

    p0 = [f for f in results["failures"] if f["severity"] == "P0"]
    p1 = [f for f in results["failures"] if f["severity"] == "P1"]
    if p0:
        results["status"] = "NOT_TRAINING_READY"
    elif p1 or results["warnings"]:
        results["status"] = "TRAINING_READY_WITH_WARNINGS"
    else:
        results["status"] = "TRAINING_READY"

    n_pass = sum(1 for c in checks if c.passed)
    print(f"\n{'='*70}")
    print(f"VERDICT: {results['status']}  ({n_pass}/{len(checks)} passed)")
    print(f"{'='*70}")
    if p0:
        for f in p0:
            print(f"  P0 ✗ {f['check']}: {f['details']}")
    if p1:
        for f in p1:
            print(f"  P1 ✗ {f['check']}: {f['details']}")

    # Print diversity summary
    div = results.get("diversity", {})
    if "event_families" in div:
        print(f"\nEvent families: {div['event_families']}")
    if "splits" in div:
        print(f"Splits: {div['splits']}")
    bal = results.get("balance", {})
    print(
        f"Balance: {bal.get('steady_frac', 0)*100:.1f}% steady, "
        f"{(1-bal.get('steady_frac', 1))*100:.1f}% transient"
    )
    bl = results.get("baseline", {})
    if bl:
        print(
            f"Persistence baseline: P_MAE={bl.get('pressure_persistence_MAE_bar', '?')} bar, "
            f"LP_MAE={bl.get('linepack_persistence_MAE_tonnes', '?')} tonnes"
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="QA Analysis for INLET-OUTLET Dataset")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--max-load", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output) if args.output else dataset_dir / "qa"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = run_qa(dataset_dir, args.max_load)

    qa_path = output_dir / "qa_report.json"
    with open(qa_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nReport saved: {qa_path}")


if __name__ == "__main__":
    main()

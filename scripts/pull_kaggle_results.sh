#!/usr/bin/env bash
# ==============================================================================
# SPEC-KAGGLE-TRAIN-V1.0 — Kaggle Kernel Result Puller & PyArrow Schema Verifier
# ==============================================================================
# Downloads completed Kaggle kernel outputs into:
#   data/projections_prod/eval_runs/<kernel-slug>/
# and validates predictions_eval.parquet against the exact Tab 5 Causal Baseline
# Arena schema (10 required columns) plus summarizes eval_scorecard.json if found.
#
# Usage:
#   bash scripts/pull_kaggle_results.sh <kernel-slug> [--user <username>] [--dest <dir>] [--dry-run] [--verify-only]
#   bash scripts/pull_kaggle_results.sh --verify-only <dir-or-predictions_eval.parquet>
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# Resolve Repository Root & Defaults
# ------------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PIPETWIN_REPO_ROOT:-}" ]]; then
    REPO_ROOT="$(cd "${PIPETWIN_REPO_ROOT}" && pwd)"
elif [[ "$(basename "${SCRIPT_DIR}")" == "scripts" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    REPO_ROOT="${SCRIPT_DIR}"
fi
cd "${REPO_ROOT}"

if [[ -n "${PIPETWIN_PYTHON:-}" ]]; then
    PYTHON_BIN="${PIPETWIN_PYTHON}"
elif [[ -x "./venv/bin/python" ]]; then
    PYTHON_BIN="./venv/bin/python"
else
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

EVAL_RUNS_ROOT="${PIPETWIN_EVAL_RUNS_DIR:-data/projections_prod/eval_runs}"
KAGGLE_USER="${KAGGLE_USERNAME:-}"
KERNEL_SLUG=""
DEST_PATH=""
DRY_RUN=0
VERIFY_ONLY=0

usage() {
    cat <<'EOF'
Usage:
  bash scripts/pull_kaggle_results.sh <kernel-slug> [options]
  bash scripts/pull_kaggle_results.sh --verify-only <dir-or-parquet-path>

Examples:
  bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --user <kaggle_username>
  bash scripts/pull_kaggle_results.sh pipetwin-v4-1-train-pi-gru --verify-only --dest /tmp/test_run

Options:
  --user <kaggle_username>   Kaggle account username (defaults to $KAGGLE_USERNAME
                             or ~/.kaggle/kaggle.json). Also accepts '<user>/<slug>'
                             as positional argument.
  --dest <path>              Destination directory (default:
                             data/projections_prod/eval_runs/<kernel-slug>/) or
                             direct path to predictions_eval.parquet with --verify-only.
  --dry-run                  Print the planned kaggle download & verification steps
                             without contacting Kaggle.
  --verify-only              Skip download and only verify predictions_eval.parquet
                             schema & eval_scorecard.json under --dest / target path.
  -h, --help                 Show this help message and exit 0.
EOF
}

declare -a POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --user)
            [[ $# -ge 2 ]] || { echo "[ERROR] --user requires an argument." >&2; exit 2; }
            KAGGLE_USER="$2"
            shift 2
            ;;
        --dest)
            [[ $# -ge 2 ]] || { echo "[ERROR] --dest requires an argument." >&2; exit 2; }
            DEST_PATH="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --verify-only)
            VERIFY_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

# Parse positional argument cleanly (supports <slug>, <user>/<slug>, or direct path under --verify-only)
if [[ "${#POSITIONAL[@]}" -gt 1 ]]; then
    echo "[ERROR] Too many positional arguments: ${POSITIONAL[*]}" >&2
    usage >&2
    exit 2
elif [[ "${#POSITIONAL[@]}" -eq 1 ]]; then
    ARG0="${POSITIONAL[0]}"
    if [[ "${VERIFY_ONLY}" -eq 1 && -z "${DEST_PATH}" && ( -e "${ARG0}" || "${ARG0}" == *.parquet || "${ARG0}" == */* ) ]]; then
        DEST_PATH="${ARG0}"
    elif [[ "${ARG0}" == */* ]]; then
        PARSED_USER="${ARG0%%/*}"
        KERNEL_SLUG="${ARG0#*/}"
        if [[ -z "${KAGGLE_USER}" ]]; then
            KAGGLE_USER="${PARSED_USER}"
        fi
    else
        KERNEL_SLUG="${ARG0}"
    fi
fi

if [[ "${VERIFY_ONLY}" -eq 0 && -z "${KERNEL_SLUG}" ]]; then
    echo "[ERROR] <kernel-slug> is required (e.g. pipetwin-v4-1-train-pi-gru)." >&2
    usage >&2
    exit 2
fi

if [[ -z "${DEST_PATH}" ]]; then
    if [[ -n "${KERNEL_SLUG}" ]]; then
        DEST_PATH="${EVAL_RUNS_ROOT}/${KERNEL_SLUG}"
    else
        echo "[ERROR] --verify-only requires a target path or <kernel-slug> / --dest <dir>." >&2
        usage >&2
        exit 2
    fi
fi

# Resolve Kaggle username when downloading (or printing dry-run download command)
if [[ "${VERIFY_ONLY}" -eq 0 ]]; then
    if [[ -z "${KAGGLE_USER}" ]]; then
        for _kaggle_cfg in "${HOME}/.kaggle/kaggle.json" "${HOME}/.kaggle/credentials.json"; do
            if [[ -f "${_kaggle_cfg}" ]]; then
                KAGGLE_USER="$("${PYTHON_BIN}" -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
try:
    data = json.loads(p.read_text(encoding="utf-8"))
    print(str(data.get("username") or "").strip())
except Exception:
    pass
' "${_kaggle_cfg}")"
                if [[ -n "${KAGGLE_USER}" ]]; then
                    break
                fi
            fi
        done
    fi

    if [[ -z "${KAGGLE_USER}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            KAGGLE_USER="dryrun-user"
            echo "[DRY-RUN] No --user / KAGGLE_USERNAME / ~/.kaggle/{kaggle,credentials}.json found; using '${KAGGLE_USER}'."
        else
            echo "[ERROR] Kaggle username is required. Pass --user <kaggle_username>, set KAGGLE_USERNAME, or configure ~/.kaggle/kaggle.json (or ~/.kaggle/credentials.json)." >&2
            exit 2
        fi
    fi

    KAGGLE_BIN="${PIPETWIN_KAGGLE_BIN:-}"
    if [[ -z "${KAGGLE_BIN}" ]]; then
        if command -v kaggle >/dev/null 2>&1; then
            KAGGLE_BIN="$(command -v kaggle)"
        elif [[ -f "${REPO_ROOT}/venv/bin/kaggle" && -x "${REPO_ROOT}/venv/bin/kaggle" ]]; then
            KAGGLE_BIN="${REPO_ROOT}/venv/bin/kaggle"
        else
            KAGGLE_BIN="kaggle"
        fi
    fi

    _kaggle_bin_available() {
        local bin="$1"
        if [[ "${bin}" == */* ]]; then
            [[ -f "${bin}" && -x "${bin}" ]]
        else
            local resolved=""
            resolved="$(command -v "${bin}" 2>/dev/null || true)"
            [[ -n "${resolved}" && -f "${resolved}" && -x "${resolved}" ]]
        fi
    }

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] Planned Kaggle kernel output download:"
        echo "          mkdir -p \"${DEST_PATH}\""
        echo "          \"${KAGGLE_BIN}\" kernels output \"${KAGGLE_USER}/${KERNEL_SLUG}\" -p \"${DEST_PATH}\""
        echo "[DRY-RUN] Planned PyArrow schema validation target: ${DEST_PATH}/predictions_eval.parquet"
        exit 0
    fi

    if ! _kaggle_bin_available "${KAGGLE_BIN}"; then
        echo "[ERROR] Kaggle CLI not found ('${KAGGLE_BIN}'). Install with: ./venv/bin/python -m pip install kaggle" >&2
        exit 2
    fi

    echo "[PULL] Downloading outputs for ${KAGGLE_USER}/${KERNEL_SLUG} -> ${DEST_PATH}/..."
    mkdir -p "${DEST_PATH}"
    "${KAGGLE_BIN}" kernels output "${KAGGLE_USER}/${KERNEL_SLUG}" -p "${DEST_PATH}"

    # Promote /kaggle/working/runs/{predictions_eval.parquet,eval_scorecard.json} to <dest>/ without duplicates
    if [[ ! -f "${DEST_PATH}/predictions_eval.parquet" && -f "${DEST_PATH}/runs/predictions_eval.parquet" ]]; then
        mv -f "${DEST_PATH}/runs/predictions_eval.parquet" "${DEST_PATH}/predictions_eval.parquet"
    fi
    if [[ ! -f "${DEST_PATH}/eval_scorecard.json" && -f "${DEST_PATH}/runs/eval_scorecard.json" ]]; then
        mv -f "${DEST_PATH}/runs/eval_scorecard.json" "${DEST_PATH}/eval_scorecard.json"
    fi
fi

# ------------------------------------------------------------------------------
# Validate predictions_eval.parquet / master_predictions.parquet Schema via PyArrow & Summarize Scorecard
# ------------------------------------------------------------------------------
echo "[VERIFY] Validating evaluation predictions parquet at ${DEST_PATH}..."
"${PYTHON_BIN}" - "${DEST_PATH}" <<'PY'
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

REQUIRED_COLUMNS = (
    "scenario_id",
    "t0_s",
    "split",
    "window_class",
    "model_name",
    "P_ends_pred",
    "linepack_pred_kg",
    "alpha_eps_hat",
    "k_c_hat",
    "eps_drift_hat",
)

target = Path(sys.argv[1])
parquet_path: Path | None = None
search_root: Path = target.parent if target.is_file() else target

if target.is_file():
    parquet_path = target
elif target.is_dir():
    for rel in (
        "predictions_eval.parquet",
        "runs/predictions_eval.parquet",
        "master_predictions.parquet",
        "runs/final_benchmark/master_predictions.parquet",
        "final_benchmark/master_predictions.parquet",
    ):
        cand = target / rel
        if cand.is_file():
            parquet_path = cand
            break
    if parquet_path is None:
        for pat in ("predictions_eval.parquet", "master_predictions.parquet"):
            matches = sorted(target.rglob(pat))
            if matches:
                parquet_path = matches[0]
                break

if parquet_path is None or not parquet_path.is_file():
    print(f"[ERROR] predictions_eval.parquet / master_predictions.parquet not found under: {target}", file=sys.stderr)
    raise SystemExit(1)

pf = pq.ParquetFile(parquet_path, memory_map=False)
schema_names = list(pf.schema_arrow.names)
missing = [c for c in REQUIRED_COLUMNS if c not in schema_names]
if missing:
    print(
        f"[ERROR] Schema validation FAILED for {parquet_path}: missing required columns {missing}. "
        f"Found columns: {schema_names}",
        file=sys.stderr,
    )
    raise SystemExit(1)

num_rows = int(pf.metadata.num_rows)
if num_rows <= 0:
    print(f"[ERROR] Schema validation FAILED for {parquet_path}: table is empty (0 rows).", file=sys.stderr)
    raise SystemExit(1)

tbl = pf.read(columns=list(REQUIRED_COLUMNS), use_threads=False)
models = sorted({str(v) for v in tbl.column("model_name").to_pylist() if v is not None})
splits = sorted({str(v) for v in tbl.column("split").to_pylist() if v is not None})
w_classes = sorted({str(v) for v in tbl.column("window_class").to_pylist() if v is not None})

# Spot-check numeric finiteness on P_ends_pred and linepack_pred_kg
p_first = np.asarray(tbl.column("P_ends_pred")[0].as_py(), dtype=np.float64)
lp_first = np.asarray(tbl.column("linepack_pred_kg")[0].as_py(), dtype=np.float64)
if p_first.size == 0 or not np.all(np.isfinite(p_first)):
    print(f"[ERROR] Non-finite or empty P_ends_pred in first row of {parquet_path}.", file=sys.stderr)
    raise SystemExit(1)
if lp_first.size == 0 or not np.all(np.isfinite(lp_first)):
    print(f"[ERROR] Non-finite or empty linepack_pred_kg in first row of {parquet_path}.", file=sys.stderr)
    raise SystemExit(1)

print(f"[VERIFY] PASS — {parquet_path}")
print(f"         rows          : {num_rows:,}")
print(f"         models        : {', '.join(models) or '(none)'}")
print(f"         splits        : {', '.join(splits) or '(none)'}")
print(f"         window_class  : {', '.join(w_classes) or '(none)'}")
print(f"         P_ends_pred   : shape[0]={p_first.shape}, finite=True")
print(f"         linepack_pred : shape[0]={lp_first.shape}, finite=True")
print(f"         columns (10/10 required): {', '.join(REQUIRED_COLUMNS)}")

# Optional eval_scorecard.json / master_scorecard.json summary
scorecard_candidates = [
    parquet_path.parent / "eval_scorecard.json",
    search_root / "eval_scorecard.json",
    search_root / "runs" / "eval_scorecard.json",
    parquet_path.parent / "master_scorecard.json",
    search_root / "master_scorecard.json",
    search_root / "runs" / "final_benchmark" / "master_scorecard.json",
]
scorecard_path = next((p for p in scorecard_candidates if p.is_file()), None)
if scorecard_path is not None:
    try:
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        print(f"[SCORECARD] Found {scorecard_path}:")
        if isinstance(sc.get("architectures"), dict) and sc["architectures"]:
            archs_eval = sc.get("architectures_evaluated") or list(sc["architectures"].keys())
            print(f"            multi-arch : {', '.join(str(a) for a in archs_eval)}")
            for a_key in archs_eval:
                a_doc = sc["architectures"].get(a_key) or {}
                fs = a_doc.get("five_split") or {}
                test_ov = (fs.get("test") or {}).get("overall") if isinstance((fs.get("test") or {}).get("overall"), dict) else (fs.get("test") or {})
                rmse = test_ov.get("rmse_bar") if isinstance(test_ov, dict) else None
                lp = test_ov.get("linepack_rmse_t") if isinstance(test_ov, dict) else None
                diag = a_doc.get("diagnostics") or {}
                eta_d = diag.get("eta_drift")
                parts = []
                if rmse is not None:
                    parts.append(f"test_RMSE={float(rmse):.4f} bar")
                if lp is not None:
                    parts.append(f"LP={float(lp):.1f} t")
                if eta_d is not None:
                    parts.append(f"eta_drift={float(eta_d):.3f}")
                if parts:
                    print(f"            {a_key:16s}: " + " | ".join(parts))
        else:
            arch = sc.get("active_arch") or sc.get("arch") or sc.get("model_name") or "unknown"
            models_exp = sc.get("models_exported") or []
            print(f"            model/arch : {arch}" + (f" (exported: {', '.join(models_exp)})" if models_exp else ""))
            splits_block = sc.get("splits") or sc.get("eval_splits") or {}
            if isinstance(splits_block, dict) and splits_block:
                for sp_name, sp_vals in splits_block.items():
                    if not isinstance(sp_vals, dict):
                        continue
                    baselines = sp_vals.get("baselines")
                    if isinstance(baselines, dict) and baselines:
                        target_models = [m for m in models_exp if m in baselines]
                        if not target_models:
                            target_models = [m for m in (arch, f"{arch}_mhe") if m in baselines]
                        if not target_models:
                            target_models = [m for m in baselines if m not in ("persistence", "causal_steady_weymouth", "damped_linear_extrap")]
                        weym_rmse = (
                            (baselines.get("causal_steady_weymouth") or {})
                            .get("overall", {})
                            .get("rmse_bar")
                        )
                        for m_key in target_models:
                            overall = (baselines.get(m_key) or {}).get("overall") or {}
                            rmse = overall.get("rmse_bar")
                            mae = overall.get("mae_bar")
                            lp = overall.get("linepack_rmse_t")
                            parts = []
                            if rmse is not None:
                                parts.append(f"RMSE={float(rmse):.4f} bar")
                            if mae is not None:
                                parts.append(f"MAE={float(mae):.4f} bar")
                            if lp is not None:
                                parts.append(f"LP={float(lp):.1f} t")
                            if weym_rmse is not None:
                                parts.append(f"Weymouth={float(weym_rmse):.4f} bar")
                            if parts:
                                print(f"            {sp_name:28s} [{m_key:16s}]: " + " | ".join(parts))
                    else:
                        overall = sp_vals.get("overall") if isinstance(sp_vals.get("overall"), dict) else sp_vals
                        rmse = overall.get("rmse_bar") or overall.get("p_rmse_bar")
                        mae = overall.get("mae_bar") or overall.get("p_mae_bar")
                        lp = overall.get("linepack_rmse_t") or overall.get("lp_rmse_t")
                        parts = []
                        if rmse is not None:
                            parts.append(f"RMSE={float(rmse):.4f} bar")
                        if mae is not None:
                            parts.append(f"MAE={float(mae):.4f} bar")
                        if lp is not None:
                            parts.append(f"LP={float(lp):.1f} t")
                        if parts:
                            print(f"            {sp_name:30s}: " + " | ".join(parts))
    except Exception as exc:
        print(f"[WARN] Could not parse {scorecard_path}: {exc}", file=sys.stderr)
PY

echo "[DONE] Results verified and ready for EDA Studio Tab 5 Causal Baseline Arena."

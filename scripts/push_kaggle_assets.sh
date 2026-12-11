#!/usr/bin/env bash
# ==============================================================================
# SPEC-KAGGLE-TRAIN-V1.0 — Idempotent Kaggle Dataset, Library & Kernel Uploader
# ==============================================================================
# Pushes private PipeTwin-450 v4.1 assets to Kaggle without mutating tracked
# manifests in Git (rewrites <KAGGLE_USERNAME> and optional v2+ self-chaining
# inside a temporary staging directory cleaned up automatically on exit):
#   1. dist_kaggle/prod8k_scada  -> <user>/pipetwin-v4-1-prod8k-scada
#      (optional --include-clean: dist_kaggle/prod8k_clean -> <user>/pipetwin-v4-1-prod8k-clean)
#   2. kaggle/lib                -> <user>/pipetwin-train-lib
#   3. kaggle/kernels/* (8x)     -> <user>/pipetwin-v4-1-{hpo,train}-{pi-gru,pi-lstm,fno-film,transformer}
#
# Usage:
#   bash scripts/push_kaggle_assets.sh [options]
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

DIST_KAGGLE_DIR="${PIPETWIN_DIST_KAGGLE_DIR:-dist_kaggle}"
KAGGLE_USER="${KAGGLE_USERNAME:-}"
DRY_RUN=0
SELECTIVE=0
PUSH_DATASETS=0
PUSH_LIB=0
PUSH_KERNELS=0
ENABLE_SELF_CHAIN=0
INCLUDE_CLEAN=0
NO_RUN=0
ACCELERATOR=""
VERSION_MSG=""
declare -a KERNEL_FILTERS=()

# Ordered dependency sequence: Stage-A HPO first, then Stage-B Train, then Calibration & Final Benchmarks
ALL_KERNEL_DIRS=(
    "hpo_pi_gru"
    "hpo_pi_lstm"
    "hpo_fno_film"
    "hpo_transformer"
    "train_pi_gru"
    "train_pi_lstm"
    "train_fno_film"
    "train_transformer"
    "bench_calibration_pi_gru"
    "bench_final_multi_arch"
)

usage() {
    cat <<'EOF'
Usage: bash scripts/push_kaggle_assets.sh [options]

Options:
  --user <kaggle_username>   Kaggle account username (defaults to $KAGGLE_USERNAME
                             or ~/.kaggle/kaggle.json; in --dry-run defaults to
                             'dryrun-user' if unset).
  --dry-run                  Validate manifests/scripts, stage rewritten metadata in
                             a temp directory, and print planned kaggle commands
                             without uploading.
  --only-lib, --lib-only     Push only kaggle/lib (pipetwin-train-lib).
  --only-kernels, --kernels-only
                             Push only the 8 kernels under kaggle/kernels/.
  --only-datasets, --datasets-only
                             Push only dist_kaggle/prod8k_scada (and clean if
                             --include-clean is set).
  --enable-self-chain        For v2+ resumes: append each kernel's own slug to
                             kernel_sources in the temp staging copy (never
                             dirties tracked Git manifests).
  --include-clean            Also push dist_kaggle/prod8k_clean as private dataset
                             pipetwin-v4-1-prod8k-clean.
  --kernel <dir_or_slug>     Restrict kernel push to matching kernel dir or slug
                             (may be specified multiple times).
  --no-run                   Pass '--no-run' (Quick Save) to 'kaggle kernels push'
                             so kernels are created/updated without starting a
                             batch GPU session immediately.
  --accelerator <acc>        Pass '--accelerator <acc>' to 'kaggle kernels push'
                             (e.g. 'NvidiaTeslaT4' for GPU T4 x2).
  --dist-kaggle-dir <dir>    Override local Kaggle dataset staging dir
                             (default: dist_kaggle or $PIPETWIN_DIST_KAGGLE_DIR).
  -m, --message <text>       Version note for 'kaggle datasets version'.
  -h, --help                 Show this help message and exit 0.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user)
            [[ $# -ge 2 ]] || { echo "[ERROR] --user requires an argument." >&2; exit 2; }
            KAGGLE_USER="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --only-lib|--lib-only)
            SELECTIVE=1
            PUSH_LIB=1
            shift
            ;;
        --only-kernels|--kernels-only)
            SELECTIVE=1
            PUSH_KERNELS=1
            shift
            ;;
        --only-datasets|--datasets-only)
            SELECTIVE=1
            PUSH_DATASETS=1
            shift
            ;;
        --enable-self-chain)
            ENABLE_SELF_CHAIN=1
            shift
            ;;
        --include-clean)
            INCLUDE_CLEAN=1
            shift
            ;;
        --kernel)
            [[ $# -ge 2 ]] || { echo "[ERROR] --kernel requires an argument." >&2; exit 2; }
            KERNEL_FILTERS+=("$2")
            shift 2
            ;;
        --no-run)
            NO_RUN=1
            shift
            ;;
        --accelerator)
            [[ $# -ge 2 ]] || { echo "[ERROR] --accelerator requires an argument." >&2; exit 2; }
            ACCELERATOR="$2"
            shift 2
            ;;
        --dist-kaggle-dir)
            [[ $# -ge 2 ]] || { echo "[ERROR] --dist-kaggle-dir requires an argument." >&2; exit 2; }
            DIST_KAGGLE_DIR="$2"
            shift 2
            ;;
        -m|--message)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires an argument." >&2; exit 2; }
            VERSION_MSG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${SELECTIVE}" -eq 0 ]]; then
    PUSH_DATASETS=1
    PUSH_LIB=1
    PUSH_KERNELS=1
fi

# Resolve Kaggle username from ~/.kaggle/kaggle.json or ~/.kaggle/credentials.json if not explicitly supplied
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

# Resolve kaggle CLI binary (guard against ./kaggle/ directory matching -x)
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

if [[ "${DRY_RUN}" -eq 0 ]] && ! _kaggle_bin_available "${KAGGLE_BIN}"; then
    echo "[ERROR] Kaggle CLI not found ('${KAGGLE_BIN}'). Install with: ./venv/bin/python -m pip install kaggle" >&2
    exit 2
fi

if [[ -z "${VERSION_MSG}" ]]; then
    SHORT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo 'nogit')"
    VERSION_MSG="PipeTwin-450 v4.1 sync (${SHORT_SHA})"
fi

# Temporary staging directories cleaned up automatically on exit
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/pipetwin_kaggle_push.XXXXXX")"
declare -a EXTRA_CLEANUP_DIRS=()
cleanup() {
    if [[ -n "${STAGE_ROOT:-}" && -e "${STAGE_ROOT}" ]]; then
        rm -rf "${STAGE_ROOT}"
    fi
    if [[ "${#EXTRA_CLEANUP_DIRS[@]}" -gt 0 ]]; then
        local d
        for d in "${EXTRA_CLEANUP_DIRS[@]}"; do
            if [[ -n "${d}" && -e "${d}" ]]; then
                rm -rf "${d}"
            fi
        done
    fi
}
trap cleanup EXIT

rewrite_dataset_metadata() {
    local src_meta="$1"
    local dst_meta="$2"
    local user="$3"
    local expected_slug="$4"
    "${PYTHON_BIN}" - "$src_meta" "$dst_meta" "$user" "$expected_slug" <<'PY'
import json, pathlib, sys

src_path, dst_path, user, expected_slug = sys.argv[1:5]
doc = json.loads(pathlib.Path(src_path).read_text(encoding="utf-8"))
raw_id = str(doc.get("id") or "")
slug = raw_id.split("/", 1)[-1] if "/" in raw_id else raw_id
if expected_slug and slug != expected_slug:
    raise SystemExit(f"Dataset metadata slug mismatch in {src_path}: got {slug!r}, expected {expected_slug!r}")
if not slug:
    raise SystemExit(f"Missing dataset slug in {src_path}")
doc["id"] = f"{user}/{slug}"
doc.setdefault("isPrivate", True)
pathlib.Path(dst_path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(doc["id"])
PY
}

rewrite_kernel_metadata() {
    local src_dir="$1"
    local dst_dir="$2"
    local user="$3"
    local self_chain="$4"
    "${PYTHON_BIN}" - "$src_dir" "$dst_dir" "$user" "$self_chain" <<'PY'
import ast, json, pathlib, shutil, sys

src_dir = pathlib.Path(sys.argv[1])
dst_dir = pathlib.Path(sys.argv[2])
user = sys.argv[3]
self_chain = sys.argv[4] == "1"

dst_dir.mkdir(parents=True, exist_ok=True)
meta_src = src_dir / "kernel-metadata.json"
doc = json.loads(meta_src.read_text(encoding="utf-8"))

def _rebind(ref: str) -> str:
    slug = str(ref).split("/", 1)[-1]
    return f"{user}/{slug}"

own_id = _rebind(doc["id"])
doc["id"] = own_id
doc["dataset_sources"] = [_rebind(x) for x in doc.get("dataset_sources", [])]
ks = [_rebind(x) for x in doc.get("kernel_sources", [])]
if self_chain and own_id not in ks:
    ks.append(own_id)
doc["kernel_sources"] = ks

code_file = str(doc.get("code_file") or "")
code_src = src_dir / code_file
if not code_src.is_file():
    raise SystemExit(f"Kernel code_file not found: {code_src}")
# Validate Python syntax before upload
ast.parse(code_src.read_text(encoding="utf-8"), filename=str(code_src))

for item in src_dir.iterdir():
    if item.name == "__pycache__" or item.name == "kernel-metadata.json":
        continue
    dst_item = dst_dir / item.name
    if item.is_dir():
        shutil.copytree(item, dst_item)
    else:
        shutil.copy2(item, dst_item)

(dst_dir / "kernel-metadata.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"id": own_id, "kernel_sources": ks, "dataset_sources": doc["dataset_sources"]}))
PY
}

push_dataset_dir() {
    local label="$1"
    local src_dir="$2"
    local fallback_meta="$3"
    local expected_slug="$4"
    local dir_mode="$5"

    local target_id="${KAGGLE_USER}/${expected_slug}"
    if [[ ! -d "${src_dir}" ]]; then
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "[DRY-RUN][WARN] ${label} directory '${src_dir}' does not exist yet (validating template ${fallback_meta})."
            if [[ -f "${fallback_meta}" ]]; then
                local staged_meta="${STAGE_ROOT}/${expected_slug}_dataset-metadata.json"
                target_id="$(rewrite_dataset_metadata "${fallback_meta}" "${staged_meta}" "${KAGGLE_USER}" "${expected_slug}")"
                echo "[DRY-RUN] Planned dataset upload (${label}):"
                echo "          ${KAGGLE_BIN} datasets create -p <staged:${src_dir}> --dir-mode ${dir_mode}"
                echo "          (or if '${target_id}' exists: ${KAGGLE_BIN} datasets version -p <staged:${src_dir}> -m \"${VERSION_MSG}\" --dir-mode ${dir_mode})"
            else
                echo "[ERROR] Missing dataset metadata template: ${fallback_meta}" >&2
                exit 2
            fi
            return 0
        else
            echo "[ERROR] Missing ${label} directory: ${src_dir}" >&2
            echo "        Generate it first via: ./venv/bin/python scripts/prod8k_ops.py export-kaggle-dataset" >&2
            exit 2
        fi
    fi

    local meta_src="${src_dir}/dataset-metadata.json"
    if [[ ! -f "${meta_src}" ]]; then
        if [[ -f "${fallback_meta}" ]]; then
            meta_src="${fallback_meta}"
        else
            echo "[ERROR] Missing dataset-metadata.json in ${src_dir} and no template at ${fallback_meta}" >&2
            exit 2
        fi
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        local staged_meta="${STAGE_ROOT}/${expected_slug}_dataset-metadata.json"
        target_id="$(rewrite_dataset_metadata "${meta_src}" "${staged_meta}" "${KAGGLE_USER}" "${expected_slug}")"
        echo "[DRY-RUN] Validated ${label} (${src_dir}) -> ${target_id}"
        echo "          ${KAGGLE_BIN} datasets create -p <staged:${src_dir}> --dir-mode ${dir_mode}"
        echo "          (or if '${target_id}' exists: ${KAGGLE_BIN} datasets version -p <staged:${src_dir}> -m \"${VERSION_MSG}\" --dir-mode ${dir_mode})"
        return 0
    fi

    # Stage a clean copy (same-filesystem hardlinks when possible) so source metadata stays untouched
    local stage_dir=""
    if [[ -w "$(dirname "${src_dir}")" ]]; then
        stage_dir="$(mktemp -d "$(dirname "${src_dir}")/.kaggle_stage_${expected_slug}.XXXXXX")"
        EXTRA_CLEANUP_DIRS+=("${stage_dir}")
    else
        stage_dir="${STAGE_ROOT}/${expected_slug}"
        mkdir -p "${stage_dir}"
    fi

    "${PYTHON_BIN}" - "$src_dir" "$stage_dir" <<'PY'
import os, pathlib, shutil, sys

src_root = pathlib.Path(sys.argv[1]).resolve()
dst_root = pathlib.Path(sys.argv[2]).resolve()

IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store", "dataset-metadata.json"}

def copy_or_link(src: pathlib.Path, dst: pathlib.Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

for root, dirs, files in os.walk(src_root):
    dirs[:] = [d for d in sorted(dirs) if d not in IGNORE_NAMES and not d.startswith(".kaggle_stage_")]
    rel = pathlib.Path(root).relative_to(src_root)
    out_dir = dst_root / rel
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in sorted(files):
        if fname in IGNORE_NAMES or fname.endswith(".pyc") or fname.endswith(".tmp"):
            continue
        copy_or_link(pathlib.Path(root) / fname, out_dir / fname)
PY

    target_id="$(rewrite_dataset_metadata "${meta_src}" "${stage_dir}/dataset-metadata.json" "${KAGGLE_USER}" "${expected_slug}")"

    echo "[PUSH] Dataset ${label} -> ${target_id} (--dir-mode ${dir_mode})..."
    if "${KAGGLE_BIN}" datasets status "${target_id}" >/dev/null 2>&1; then
        "${KAGGLE_BIN}" datasets version -p "${stage_dir}" -m "${VERSION_MSG}" --dir-mode "${dir_mode}"
    else
        "${KAGGLE_BIN}" datasets create -p "${stage_dir}" --dir-mode "${dir_mode}"
    fi
}

kernel_selected() {
    local kdir="$1"
    local kslug="$2"
    if [[ "${#KERNEL_FILTERS[@]}" -eq 0 ]]; then
        return 0
    fi
    local f
    for f in "${KERNEL_FILTERS[@]}"; do
        if [[ "${f}" == "${kdir}" || "${f}" == "${kslug}" || "${f}" == "${KAGGLE_USER}/${kslug}" ]]; then
            return 0
        fi
    done
    return 1
}

echo "========================================================================"
echo " SPEC-KAGGLE-TRAIN-V1.0 — Kaggle Asset Pusher"
echo " Repo root   : ${REPO_ROOT}"
echo " Kaggle user : ${KAGGLE_USER}"
echo " Dry run     : ${DRY_RUN}"
echo " Self-chain  : ${ENABLE_SELF_CHAIN}"
echo " Scope       : datasets=${PUSH_DATASETS} (clean=${INCLUDE_CLEAN}), lib=${PUSH_LIB}, kernels=${PUSH_KERNELS}"
echo "========================================================================"

if [[ "${PUSH_DATASETS}" -eq 1 ]]; then
    push_dataset_dir \
        "prod8k_scada" \
        "${DIST_KAGGLE_DIR}/prod8k_scada" \
        "kaggle/datasets/prod8k_scada_metadata.json" \
        "pipetwin-v4-1-prod8k-scada" \
        "tar"

    if [[ "${INCLUDE_CLEAN}" -eq 1 ]]; then
        push_dataset_dir \
            "prod8k_clean" \
            "${DIST_KAGGLE_DIR}/prod8k_clean" \
            "kaggle/datasets/prod8k_clean_metadata.json" \
            "pipetwin-v4-1-prod8k-clean" \
            "tar"
    fi
fi

if [[ "${PUSH_LIB}" -eq 1 ]]; then
    push_dataset_dir \
        "pipetwin-train-lib" \
        "kaggle/lib" \
        "kaggle/lib/dataset-metadata.json" \
        "pipetwin-train-lib" \
        "tar"
fi

declare -a FAILED_KERNELS=()
if [[ "${PUSH_KERNELS}" -eq 1 ]]; then
    MATCHED_KERNELS=0
    for kdir in "${ALL_KERNEL_DIRS[@]}"; do
        src_kdir="kaggle/kernels/${kdir}"
        if [[ ! -f "${src_kdir}/kernel-metadata.json" ]]; then
            echo "[ERROR] Missing kernel metadata: ${src_kdir}/kernel-metadata.json" >&2
            exit 2
        fi
        kslug="$("${PYTHON_BIN}" -c '
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(str(d["id"]).split("/", 1)[-1])
' "${src_kdir}/kernel-metadata.json")"

        if ! kernel_selected "${kdir}" "${kslug}"; then
            continue
        fi
        MATCHED_KERNELS=$(( MATCHED_KERNELS + 1 ))

        staged_kdir="${STAGE_ROOT}/kernels/${kdir}"
        summary_json="$(rewrite_kernel_metadata "${src_kdir}" "${staged_kdir}" "${KAGGLE_USER}" "${ENABLE_SELF_CHAIN}")"

        declare -a push_cmd=("${KAGGLE_BIN}" kernels push -p "${staged_kdir}")
        if [[ -n "${ACCELERATOR}" ]]; then
            push_cmd+=(--accelerator "${ACCELERATOR}")
        fi
        if [[ "${NO_RUN}" -eq 1 ]]; then
            push_cmd+=(--no-run)
        fi

        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "[DRY-RUN] Validated kernel ${kdir} -> ${summary_json}"
            echo "          ${push_cmd[*]}"
        else
            echo "[PUSH] Kernel ${kdir} -> ${KAGGLE_USER}/${kslug} (self_chain=${ENABLE_SELF_CHAIN}, no_run=${NO_RUN}${ACCELERATOR:+, acc=${ACCELERATOR}})..."
            push_out=""
            push_rc=0
            if push_out="$("${push_cmd[@]}" 2>&1)"; then
                push_rc=0
            else
                push_rc=$?
            fi
            printf '%s\n' "${push_out}"
            if [[ "${push_rc}" -ne 0 ]] || printf '%s\n' "${push_out}" | grep -qi "Kernel push error"; then
                FAILED_KERNELS+=("${kdir} (${KAGGLE_USER}/${kslug})")
            fi
        fi
    done

    if [[ "${#KERNEL_FILTERS[@]}" -gt 0 && "${MATCHED_KERNELS}" -eq 0 ]]; then
        echo "[ERROR] --kernel filter(s) matched 0 kernels: ${KERNEL_FILTERS[*]}" >&2
        exit 2
    fi
fi

if [[ "${#FAILED_KERNELS[@]}" -gt 0 ]]; then
    echo "========================================================================" >&2
    echo "[ERROR] Kernel push failed for ${#FAILED_KERNELS[@]} kernel(s): ${FAILED_KERNELS[*]}" >&2
    echo "        Tip: Use --no-run to save without launching GPU sessions, or queue <= 2 GPU kernels at a time." >&2
    echo "========================================================================" >&2
    exit 1
fi

echo "========================================================================"
if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo " DRY-RUN COMPLETE — All manifests & kernel scripts validated cleanly."
elif [[ -n "${ACCELERATOR}" ]]; then
    echo " KAGGLE PUSH COMPLETE (accelerator=${ACCELERATOR}, no_run=${NO_RUN})."
else
    echo " KAGGLE PUSH COMPLETE — Select 'GPU T4 x2' in Kaggle Web UI before Commit (or pass --accelerator NvidiaTeslaT4)."
fi
echo "========================================================================"

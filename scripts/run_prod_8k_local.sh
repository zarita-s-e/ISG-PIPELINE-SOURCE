#!/usr/bin/env bash
# ==============================================================================
# SPEC-OPS-8K-V1.0 — Local 8k Production Data Pipeline, QA Audit & Colab Export
# ==============================================================================
# Executes the full Stage-1 local production workflow:
#   1. Hard-fail pre-flight guards (thread pinning, >=10 GiB disk, clean git,
#      validate_repo.py --skip-pytest).
#   2. Dyadic 4-block Phase-1 generation (sobol_idx 0..8191 + 3x80 OOD in b0)
#      into data/physics_pool_prod/ with resumability (dataset_card.json check),
#      sleep 15 thermal cooldown, nice -n 5, and systemd-inhibit --what=sleep:idle.
#   3. Declarative scaling views: pool-v4.1-prod-{2k,4k,8k}.json.
#   4. Phase-2 compilation of modal_scada and modal_clean into data/projections_prod/
#      with zero PDE re-runs.
#   5. Full 12-gate ISO/IEC 5259-2:2024 --production audits on both projections
#      (hard stop on non-zero exit).
#   6. Immutable sealing: chmod -R a-w data/physics_pool_prod/{campaigns,ood_packs,views}.
#   7. Uncompressed Colab bundle export into dist_colab/ with sha256sums.txt and
#      prod8k_handoff_manifest.json.
#
# Usage:
#   ./scripts/run_prod_8k_local.sh [--preflight-only] [--help]
# ==============================================================================

set -euo pipefail

PREFLIGHT_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preflight-only)
            PREFLIGHT_ONLY=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: ./scripts/run_prod_8k_local.sh [--preflight-only] [--help]

Options:
  --preflight-only   Run all 4 SPEC-OPS-8K-V1.0 pre-flight guards and exit 0.
  -h, --help         Show this help text and exit 0.
EOF
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

# ------------------------------------------------------------------------------
# Resolve Repository Root & Runtime Paths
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

PYTHON_BIN="${PIPETWIN_PYTHON:-./venv/bin/python}"
PHYSICS_POOL_DIR="${PIPETWIN_PHYSICS_POOL_DIR:-data/physics_pool_prod}"
PROJECTIONS_DIR="${PIPETWIN_PROJECTIONS_DIR:-data/projections_prod}"
DIST_COLAB_DIR="${PIPETWIN_DIST_COLAB_DIR:-dist_colab}"
OPS_HELPER="${PIPETWIN_OPS_HELPER:-${REPO_ROOT}/scripts/prod8k_ops.py}"

CFG_B0="${PIPETWIN_CFG_B0:-configs/dg_v4_1_prod8k_b0.yaml}"
CFG_BNEXT="${PIPETWIN_CFG_BNEXT:-configs/dg_v4_1_prod8k_bnext.yaml}"
CFG_PREP_SCADA="${PIPETWIN_CFG_PREP_SCADA:-configs/prepare_v4_1_1h_168h.yaml}"
CFG_PREP_CLEAN="${PIPETWIN_CFG_PREP_CLEAN:-configs/prepare_v4_1_1h_168h_clean.yaml}"

SOBOL_BLOCK_SIZE="${PIPETWIN_SOBOL_BLOCK_SIZE:-2048}"
MIN_AVAIL_KIB="${PIPETWIN_MIN_AVAIL_KIB:-10485760}"
COOLDOWN_S="${PIPETWIN_COOLDOWN_S:-15}"

VIEW_ID="pool-v4.1-prod-8k"
TAG_SCADA="proj_1h_lh13_lf168_modal_scada"
TAG_CLEAN="proj_1h_lh13_lf168_modal_clean"
TAR_SCADA="pipetwin_v4_1_prod8k_modal_scada.tar"
TAR_CLEAN="pipetwin_v4_1_prod8k_modal_clean.tar"

# ------------------------------------------------------------------------------
# Pre-Flight Guard 1: Thread Pinning (Zero SMT Thrashing, 4 Physical Cores)
# ------------------------------------------------------------------------------
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg

echo "========================================================================"
echo " SPEC-OPS-8K-V1.0 — Local 8k Production Pipeline"
echo " Repo root : ${REPO_ROOT}"
echo " Pool dir  : ${PHYSICS_POOL_DIR}"
echo " Proj dir  : ${PROJECTIONS_DIR}"
echo " Colab dir : ${DIST_COLAB_DIR}"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Pre-Flight Guard 2: Disk Space Floor (>= 10 GiB = 10,485,760 KiB)
# ------------------------------------------------------------------------------
AVAIL_KIB="$(df --output=avail . | tail -n 1 | tr -d '[:space:]')"
if ! [[ "${AVAIL_KIB}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] Unable to parse free disk space from 'df --output=avail .': '${AVAIL_KIB}'" >&2
    exit 2
fi
if (( AVAIL_KIB < MIN_AVAIL_KIB )); then
    echo "[ERROR] Disk space floor failed: ${AVAIL_KIB} KiB available, require >= ${MIN_AVAIL_KIB} KiB (10 GiB)." >&2
    exit 2
fi
echo "[PREFLIGHT 1/4] Thread pinning exported (OMP/OPENBLAS/MKL/NUMBA=1, MPLBACKEND=Agg, --workers 4)."
echo "[PREFLIGHT 2/4] Disk space OK: ${AVAIL_KIB} KiB >= ${MIN_AVAIL_KIB} KiB."

# ------------------------------------------------------------------------------
# Pre-Flight Guard 3: Clean Git Tree (--production Mandate, Exit 2 if Dirty)
# ------------------------------------------------------------------------------
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "[ERROR] '${REPO_ROOT}' is not a valid git working tree; QM-A0-LINEAGE requires git." >&2
    exit 2
fi
GIT_PORCELAIN="$(git status --porcelain)"
if [[ -n "${GIT_PORCELAIN}" ]]; then
    echo "[ERROR] Clean git working tree required (--production mandate). Uncommitted changes detected:" >&2
    echo "${GIT_PORCELAIN}" | head -n 25 >&2
    exit 2
fi
GIT_SHA="$(git rev-parse HEAD)"
echo "[PREFLIGHT 3/4] Clean git tree verified (HEAD=${GIT_SHA})."

# ------------------------------------------------------------------------------
# Pre-Flight Guard 4: Repository Hygiene (validate_repo.py --skip-pytest)
# ------------------------------------------------------------------------------
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[ERROR] Python interpreter not found or not executable: ${PYTHON_BIN}" >&2
    exit 2
fi
if [[ "${PIPETWIN_SKIP_VALIDATE_REPO:-0}" != "1" ]]; then
    echo "[PREFLIGHT 4/4] Running ${PYTHON_BIN} validate_repo.py --skip-pytest..."
    "${PYTHON_BIN}" validate_repo.py --skip-pytest
else
    echo "[PREFLIGHT 4/4] Skipping validate_repo.py (PIPETWIN_SKIP_VALIDATE_REPO=1)."
fi

if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
    echo "[SPEC-OPS-8K] All 4 pre-flight guards PASSED (--preflight-only). Exiting cleanly."
    exit 0
fi

# ------------------------------------------------------------------------------
# Helper: nice -n 5 wrapped in systemd-inhibit --what=sleep:idle (with fallback)
# ------------------------------------------------------------------------------
run_inhibited_nice() {
    if command -v systemd-inhibit >/dev/null 2>&1 && \
       systemd-inhibit --what=sleep:idle --who="pipetwin-prod-8k" --why="PipeTwin-450 8k production run" true >/dev/null 2>&1; then
        systemd-inhibit --what=sleep:idle --who="pipetwin-prod-8k" --why="PipeTwin-450 8k production run" \
            nice -n 5 "$@"
    else
        echo "[WARN] systemd-inhibit unavailable in this environment; running with nice -n 5 only." >&2
        nice -n 5 "$@"
    fi
}

# ------------------------------------------------------------------------------
# Stage 1: Dyadic 4-Block Phase-1 Generation (sobol_idx 0..8191 + 3x80 OOD)
# ------------------------------------------------------------------------------
for block_idx in 0 1 2 3; do
    campaign_id="cmp_202612_prod8k_b${block_idx}"
    sobol_start=$(( block_idx * SOBOL_BLOCK_SIZE ))
    sobol_end=$(( sobol_start + SOBOL_BLOCK_SIZE ))
    campaign_dir="${PHYSICS_POOL_DIR}/campaigns/${campaign_id}"
    card_path="${campaign_dir}/dataset_card.json"

    if [[ "${block_idx}" -eq 0 ]]; then
        block_cfg="${CFG_B0}"
        block_view="pool-v4.1-prod-2k"
    elif [[ "${block_idx}" -eq 1 ]]; then
        block_cfg="${CFG_BNEXT}"
        block_view="pool-v4.1-prod-4k"
    else
        block_cfg="${CFG_BNEXT}"
        block_view="pool-v4.1-prod-8k"
    fi

    if [[ -f "${card_path}" ]]; then
        echo "[PHASE 1] Block ${block_idx}/3 (${campaign_id}) already complete (${card_path} exists) — skipping."
        continue
    fi

    echo "[PHASE 1] Block ${block_idx}/3: generating ${campaign_id} sobol=[${sobol_start}, ${sobol_end}) via ${block_cfg}..."
    run_inhibited_nice "${PYTHON_BIN}" -m data_generation.cli generate \
        --config "${block_cfg}" \
        --campaign-id "${campaign_id}" \
        --view-id "${block_view}" \
        --sobol-start "${sobol_start}" \
        --physics-pool-dir "${PHYSICS_POOL_DIR}" \
        --workers 4 \
        --production

    if [[ "${block_idx}" -lt 3 ]]; then
        echo "[PHASE 1] Thermal cooldown (${COOLDOWN_S}s) before Block $(( block_idx + 1 ))..."
        if [[ "${COOLDOWN_S}" == "15" ]]; then
            sleep 15
        elif (( COOLDOWN_S > 0 )); then
            sleep "${COOLDOWN_S}"
        fi
    fi
done

# ------------------------------------------------------------------------------
# Stage 2: Declarative Scaling Views (2k, 4k, 8k)
# ------------------------------------------------------------------------------
echo "[PHASE 1] Emitting declarative scaling views under ${PHYSICS_POOL_DIR}/views/..."
"${PYTHON_BIN}" "${OPS_HELPER}" emit-views \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --repo-root "${REPO_ROOT}" \
    --production

# ------------------------------------------------------------------------------
# Stage 3: Phase-2 Compilation (modal_scada & modal_clean, 0 PDE Re-Runs)
# ------------------------------------------------------------------------------
echo "[PHASE 2] Compiling ${TAG_SCADA} (${CFG_PREP_SCADA})..."
run_inhibited_nice "${PYTHON_BIN}" -m data_generation.cli prepare-ml \
    --config "${CFG_PREP_SCADA}" \
    --view-id "${VIEW_ID}" \
    --projection-tag "${TAG_SCADA}" \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --projections-dir "${PROJECTIONS_DIR}"

echo "[PHASE 2] Compiling ${TAG_CLEAN} (${CFG_PREP_CLEAN})..."
run_inhibited_nice "${PYTHON_BIN}" -m data_generation.cli prepare-ml \
    --config "${CFG_PREP_CLEAN}" \
    --view-id "${VIEW_ID}" \
    --projection-tag "${TAG_CLEAN}" \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --projections-dir "${PROJECTIONS_DIR}"

# ------------------------------------------------------------------------------
# Stage 4: Full 12-Gate ISO/IEC 5259-2:2024 Production Audits (Hard Stop on Fail)
# ------------------------------------------------------------------------------
echo "[AUDIT] Running full production audit on ${TAG_SCADA}..."
run_inhibited_nice "${PYTHON_BIN}" -m data_generation.cli audit \
    --view-id "${VIEW_ID}" \
    --projection-tag "${TAG_SCADA}" \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --projections-dir "${PROJECTIONS_DIR}" \
    --smoke-dataloader \
    --verify-steady-branch-grad \
    --production

echo "[AUDIT] Running full production audit on ${TAG_CLEAN}..."
run_inhibited_nice "${PYTHON_BIN}" -m data_generation.cli audit \
    --view-id "${VIEW_ID}" \
    --projection-tag "${TAG_CLEAN}" \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --projections-dir "${PROJECTIONS_DIR}" \
    --smoke-dataloader \
    --verify-steady-branch-grad \
    --production

# ------------------------------------------------------------------------------
# Stage 5: Immutable Sealing (Idempotent Read-Only chmod -R a-w)
# ------------------------------------------------------------------------------
echo "[SEAL] Sealing Phase-1 Physics Pool directories read-only..."
chmod -R a-w "${PHYSICS_POOL_DIR}"/{campaigns,ood_packs,views}

# ------------------------------------------------------------------------------
# Stage 6: Colab Bundle Export (Uncompressed .tar + PVT .npz + Manifest + SHA256)
# ------------------------------------------------------------------------------
echo "[EXPORT] Packing uncompressed Colab bundles into ${DIST_COLAB_DIR}/..."
mkdir -p "${DIST_COLAB_DIR}"

tar -cf "${DIST_COLAB_DIR}/${TAR_SCADA}.tmp" \
    -C "${PROJECTIONS_DIR}" "${VIEW_ID}__${TAG_SCADA}"
mv -f "${DIST_COLAB_DIR}/${TAR_SCADA}.tmp" "${DIST_COLAB_DIR}/${TAR_SCADA}"

tar -cf "${DIST_COLAB_DIR}/${TAR_CLEAN}.tmp" \
    -C "${PROJECTIONS_DIR}" "${VIEW_ID}__${TAG_CLEAN}"
mv -f "${DIST_COLAB_DIR}/${TAR_CLEAN}.tmp" "${DIST_COLAB_DIR}/${TAR_CLEAN}"

PVT_LOCKED_SRC="$("${PYTHON_BIN}" "${OPS_HELPER}" locate-pvt --physics-pool-dir "${PHYSICS_POOL_DIR}" --field path)"
PVT_LOCKED_NAME="$(basename "${PVT_LOCKED_SRC}")"
rm -f "${DIST_COLAB_DIR}"/gerg2008_pvt_50x50_*.npz
install -m 0644 "${PVT_LOCKED_SRC}" "${DIST_COLAB_DIR}/${PVT_LOCKED_NAME}"

echo "[EXPORT] Emitting ${DIST_COLAB_DIR}/prod8k_handoff_manifest.json..."
"${PYTHON_BIN}" "${OPS_HELPER}" emit-handoff-manifest \
    --physics-pool-dir "${PHYSICS_POOL_DIR}" \
    --projections-dir "${PROJECTIONS_DIR}" \
    --dist-colab-dir "${DIST_COLAB_DIR}" \
    --view-id "${VIEW_ID}" \
    --tag-scada "${TAG_SCADA}" \
    --tag-clean "${TAG_CLEAN}" \
    --tar-scada "${TAR_SCADA}" \
    --tar-clean "${TAR_CLEAN}" \
    --repo-root "${REPO_ROOT}"

echo "[EXPORT] Generating and verifying ${DIST_COLAB_DIR}/sha256sums.txt..."
(
    cd "${DIST_COLAB_DIR}"
    sha256sum \
        "${TAR_SCADA}" \
        "${TAR_CLEAN}" \
        "${PVT_LOCKED_NAME}" \
        "prod8k_handoff_manifest.json" \
        > "sha256sums.txt.tmp"
    mv -f "sha256sums.txt.tmp" "sha256sums.txt"
    sha256sum -c "sha256sums.txt"
)

echo "========================================================================"
echo " SPEC-OPS-8K-V1.0 COMPLETE — Ready for Google Drive upload (${DIST_COLAB_DIR}/)"
echo "========================================================================"

#!/usr/bin/env bash
# Container: train every workspace directly under a folder with gsplat_train.sh,
# without trajectory videos.
#
# Usage: scripts/gsplat_train_workspaces.sh <folder> [--parameters parameters.proto.txt] [--run-name NAME]
#
# A workspace is a subfolder holding sparse/0. Each trains with the parameters
# (default gsplat_server/config/gsplat_train_drone.proto.txt, as gsplat_train.sh)
# into <workspace>/<run name> (default gsplat_output). A workspace whose run
# already has a checkpoint is skipped, so running again resumes; one that fails
# is reported and the rest still train.
set -euo pipefail

cd "$(dirname "$0")/.."
USAGE="usage: $0 <folder> [--parameters parameters.proto.txt] [--run-name NAME]"
FOLDER=${1:?${USAGE}}
shift
PARAMETERS=gsplat_server/config/gsplat_train_atlas.proto.txt
RUN_NAME=gsplat_output
while [ $# -gt 0 ]; do
  case "$1" in
    --parameters) PARAMETERS=${2:?${USAGE}}; shift ;;
    --run-name) RUN_NAME=${2:?${USAGE}}; shift ;;
    *) echo "${USAGE}" >&2; exit 1 ;;
  esac
  shift
done

log() {
  echo "[gsplat_train_workspaces $(date '+%Y-%m-%d %H:%M:%S')] $*"
}

WORKSPACES=()
for directory in "${FOLDER%/}"/*/; do
  if [ -d "${directory}sparse/0" ]; then
    WORKSPACES+=("${directory%/}")
  fi
done
if [ ${#WORKSPACES[@]} -eq 0 ]; then
  echo "No workspace with sparse/0 under ${FOLDER}" >&2
  exit 1
fi
log "${#WORKSPACES[@]} workspaces under ${FOLDER}; parameters ${PARAMETERS}; runs named ${RUN_NAME}"

STARTED=$(date +%s)
FAILED=()
INDEX=0
for WORKSPACE in "${WORKSPACES[@]}"; do
  INDEX=$((INDEX + 1))
  PROGRESS="[${INDEX}/${#WORKSPACES[@]}] $(basename "${WORKSPACE}")"
  RESULT_DIR=${WORKSPACE}/${RUN_NAME}
  # Checkpoints are only written at the last step, so one means the run finished.
  if compgen -G "${RESULT_DIR}/ckpts/ckpt_*_rank0.pt" >/dev/null; then
    log "${PROGRESS}: already trained, skipping (${RESULT_DIR})"
    continue
  fi
  log "${PROGRESS}: training into ${RESULT_DIR}"
  RUN_STARTED=$(date +%s)
  if bash scripts/gsplat_train.sh "${WORKSPACE}" "${PARAMETERS}" "${RESULT_DIR}" --disable_video; then
    log "${PROGRESS}: trained in $(( $(date +%s) - RUN_STARTED )) s"
  else
    log "${PROGRESS}: FAILED, see ${RESULT_DIR}.log"
    FAILED+=("${WORKSPACE}")
  fi
done

log "=== Finished in $(( $(date +%s) - STARTED )) s. Scores (PSNR / SSIM / LPIPS):"
for WORKSPACE in "${WORKSPACES[@]}"; do
  for STATS in "${WORKSPACE}/${RUN_NAME}"/stats/val_step*.json; do
    [ -f "${STATS}" ] || continue
    SCORES=$(python3 -c 'import json, sys
print("{psnr:.2f} / {ssim:.3f} / {lpips:.3f}".format(**json.load(open(sys.argv[1]))))' "${STATS}")
    log "  ${SCORES}  ${STATS}"
  done
done
if [ ${#FAILED[@]} -gt 0 ]; then
  log "${#FAILED[@]} failed: ${FAILED[*]}"
  exit 1
fi

#!/usr/bin/env bash
# Container: train a large scene block by block (doc/block_training.md).
#
# Usage: scripts/gsplat_train_blocks.sh <workspace> [--max-images N] [--parameters block.proto.txt]
#                                      [--output-dir DIR] [--evaluate-every N] [--skip-evaluation]
#
# Generates masks and depths enabled by the parameters (default
# gsplat_server/config/gsplat_train_block.proto.txt), then partitions sparse/0
# into tree blocks of at most --max-images training images (default 4000) and
# writes one workspace per block, holding the poses of its images and the SfM
# points they observe. Each block is then trained in turn by gsplat_train.sh
# like any workspace, which merges its depth_points.ply from its own images.
# The merge carries each block's owned Gaussians into the scene's frame,
# concatenates and stitches them, then evaluates the merged model on the
# scene's test images; each block's run has already evaluated it on its own.
# No run renders a trajectory video. evaluate_sweep.sh finally evaluates
# every block and the merged model again on every --evaluate-every-th image
# (default 8), most of which they trained on, unless --skip-evaluation.
# Results go to <workspace>/block_training_<YYYYmmdd_HHMMSS>. A stage whose
# output exists is skipped, so passing an earlier run's folder as --output-dir
# resumes it at the first unfinished block.
set -euo pipefail

cd "$(dirname "$0")/.."
USAGE="usage: $0 <workspace> [--max-images N] [--parameters block.proto.txt] [--output-dir DIR] [--evaluate-every N] [--skip-evaluation]"
WORKSPACE_PATH=${1:?${USAGE}}
shift
MAX_IMAGES=4000
BLOCK_PARAMETERS=gsplat_server/config/gsplat_train_block.proto.txt
OUTPUT_DIR=${WORKSPACE_PATH}/block_training_$(date +%Y%m%d_%H%M%S)
EVALUATE_EVERY=8
SKIP_EVALUATION=false
while [ $# -gt 0 ]; do
  case "$1" in
    --max-images) MAX_IMAGES=${2:?${USAGE}}; shift ;;
    --parameters) BLOCK_PARAMETERS=${2:?${USAGE}}; shift ;;
    --output-dir) OUTPUT_DIR=${2:?${USAGE}}; shift ;;
    --evaluate-every) EVALUATE_EVERY=${2:?${USAGE}}; shift ;;
    --skip-evaluation) SKIP_EVALUATION=true ;;
    *) echo "${USAGE}" >&2; exit 1 ;;
  esac
  shift
done
MANIFEST=${OUTPUT_DIR}/partition/tree.json
BLOCKS_DIR=${OUTPUT_DIR}/blocks
MERGED_DIR=${OUTPUT_DIR}/merged
# Each block's run sits in its workspace, where merge.RUN_NAME finds it.
RUN_NAME=gsplat_output
STEPS=7

log() {
  echo "[gsplat_train_blocks $(date '+%Y-%m-%d %H:%M:%S')] $*"
}

# Starts step $1 of STEPS titled $2, and reports how long the previous one took.
STEP_STARTED=
step() {
  if [ -n "${STEP_STARTED}" ]; then
    log "Done in $(( $(date +%s) - STEP_STARTED )) s"
  fi
  STEP_STARTED=$(date +%s)
  log "=== Step $1/${STEPS}: $2"
}

# Checkpoints are only written at the last step, so one means the run finished.
latest_checkpoint() {
  ls -v "$1"/ckpts/ckpt_*_rank0.pt 2>/dev/null | tail -n 1
}

STARTED=$(date +%s)
log "Workspace: ${WORKSPACE_PATH}"
log "Output: ${OUTPUT_DIR}"
log "Parameters: ${BLOCK_PARAMETERS}"
log "Max images per block: ${MAX_IMAGES}; evaluate every: ${EVALUATE_EVERY}; skip evaluation: ${SKIP_EVALUATION}"

source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

# The scene's test images, held out of every block.
TEST_EVERY=$(python3 -c 'import sys; from gsplat_server.parameters import load_parameters
print(load_parameters(sys.argv[1]).test_every)' "${BLOCK_PARAMETERS}")
log "Held-out test images: every ${TEST_EVERY}th"

step 1 "Masks"
bash scripts/gsplat_segment.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}"

step 2 "Depths"
# Each block merges its own depth cloud, so the scene needs only the depths.
bash scripts/gsplat_depth.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" --skip-point-cloud

step 3 "Partition"
if [ -f "${MANIFEST}" ]; then
  log "Keeping the existing partition ${MANIFEST}"
else
  python3 -m mapping.block.partition "${WORKSPACE_PATH}/sparse/0" "${OUTPUT_DIR}/partition" \
    --method tree --max-images "${MAX_IMAGES}"
fi
BLOCKS=$(python3 -c 'import json, sys; print(*(block["name"] for block in json.load(open(sys.argv[1]))["blocks"]))' \
  "${MANIFEST}")
BLOCK_COUNT=$(echo ${BLOCKS} | wc -w)
log "${BLOCK_COUNT} blocks: ${BLOCKS}"

step 4 "Block workspaces"
python3 -m mapping.block.workspaces "${WORKSPACE_PATH}" "${MANIFEST}" "${BLOCKS_DIR}" "${TEST_EVERY}"

step 5 "Block training"
INDEX=0
for BLOCK in ${BLOCKS}; do
  INDEX=$((INDEX + 1))
  RESULT_DIR=${BLOCKS_DIR}/${BLOCK}/${RUN_NAME}
  if [ -n "$(latest_checkpoint "${RESULT_DIR}")" ]; then
    log "[${INDEX}/${BLOCK_COUNT}] ${BLOCK}: already trained, skipping (${RESULT_DIR})"
    continue
  fi
  IMAGES=$(python3 -c 'import pycolmap, sys; print(pycolmap.Reconstruction(sys.argv[1]).num_reg_images())' \
    "${BLOCKS_DIR}/${BLOCK}/sparse/0")
  log "[${INDEX}/${BLOCK_COUNT}] ${BLOCK}: training on ${IMAGES} images into ${RESULT_DIR}"
  BLOCK_STARTED=$(date +%s)
  bash scripts/gsplat_train.sh "${BLOCKS_DIR}/${BLOCK}" "${BLOCK_PARAMETERS}" "${RESULT_DIR}" --disable_video
  log "[${INDEX}/${BLOCK_COUNT}] ${BLOCK}: trained in $(( $(date +%s) - BLOCK_STARTED )) s"
done

step 6 "Merge"
python3 -m mapping.block.merge "${WORKSPACE_PATH}" "${MANIFEST}" "${BLOCKS_DIR}" "${MERGED_DIR}"
if compgen -G "${MERGED_DIR}/stats/val_step*.json" >/dev/null; then
  log "The merged model is already evaluated, skipping (${MERGED_DIR}/stats)"
else
  log "Evaluating the merged model on the scene's held-out images"
  bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" "${MERGED_DIR}" \
    --ckpt "$(latest_checkpoint "${MERGED_DIR}")" --disable_video
fi

step 7 "Evaluation every ${EVALUATE_EVERY}th image"
if ${SKIP_EVALUATION}; then
  log "Skipping, as --skip-evaluation asks"
else
  INDEX=0
  for BLOCK in ${BLOCKS}; do
    INDEX=$((INDEX + 1))
    log "[${INDEX}/${BLOCK_COUNT}] ${BLOCK}"
    bash mapping/benchmark/evaluate_sweep.sh "${BLOCKS_DIR}/${BLOCK}" "${EVALUATE_EVERY}"
  done
  log "Merged model"
  # Of the output folder's runs, only merged/ has a checkpoint.
  bash mapping/benchmark/evaluate_sweep.sh "${OUTPUT_DIR}" "${EVALUATE_EVERY}" "${WORKSPACE_PATH}"
fi
log "Done in $(( $(date +%s) - STEP_STARTED )) s"

log "=== Finished in $(( $(date +%s) - STARTED )) s. Scores (PSNR / SSIM / LPIPS):"
for STATS in "${BLOCKS_DIR}"/*/"${RUN_NAME}"/stats/val_step*.json "${MERGED_DIR}"/stats/val_step*.json \
    "${BLOCKS_DIR}"/*/"${RUN_NAME}"/renders_test_every_"${EVALUATE_EVERY}"/stats/val_step*.json \
    "${MERGED_DIR}"/renders_test_every_"${EVALUATE_EVERY}"/stats/val_step*.json; do
  [ -f "${STATS}" ] || continue
  SCORES=$(python3 -c 'import json, sys
print("{psnr:.2f} / {ssim:.3f} / {lpips:.3f}".format(**json.load(open(sys.argv[1]))))' "${STATS}")
  log "  ${SCORES}  ${STATS#"${OUTPUT_DIR}"/}"
done

#!/usr/bin/env bash
# Container: train a large scene block by block (doc/block_training.md).
#
# Usage: scripts/gsplat_train_blocks.sh <workspace> [max_images] [block.proto.txt] [output_dir] [test_every]
#
# Generates masks and depths enabled by the parameters, then partitions sparse/0
# into tree blocks of at most max_images training images (default 4000),
# trains each block in turn from its images' SfM and depth points, concatenates
# the Gaussians each block owns, stitches their overlaps, and
# evaluates the merged model and renders the trajectory video with it. Every
# block and the merged model are then evaluated by evaluate_sweep.sh with
# test_every (default: the block parameters').
# Results go to <workspace>/block_training_<YYYYmmdd_HHMMSS>. A stage whose
# output exists is skipped, so passing an earlier run's folder as output_dir
# resumes it at the first unfinished block.
set -euo pipefail

cd "$(dirname "$0")/.."
WORKSPACE_PATH=${1:?usage: $0 <workspace> [max_images] [block.proto.txt] [output_dir] [test_every]}
MAX_IMAGES=${2:-4000}
BLOCK_PARAMETERS=${3:-gsplat_server/config/gsplat_train_block.proto.txt}
OUTPUT_DIR=${4:-${WORKSPACE_PATH}/block_training_$(date +%Y%m%d_%H%M%S)}
TEST_EVERY=${5:-}
MANIFEST=${OUTPUT_DIR}/partition/tree.json
echo "Block training output: ${OUTPUT_DIR}"

source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

bash scripts/gsplat_segment.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}"
bash scripts/gsplat_depth.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}"

# Checkpoints are only written at the last step, so one means the run finished.
latest_checkpoint() {
  ls -v "$1"/ckpts/ckpt_*_rank0.pt 2>/dev/null | tail -n 1
}

if [ ! -f "${MANIFEST}" ]; then
  python3 -m mapping.block_partition "${WORKSPACE_PATH}/sparse/0" "${OUTPUT_DIR}/partition" \
    --method tree --max-images "${MAX_IMAGES}"
fi

BLOCKS=$(python3 -c 'import json, sys; print(*(block["name"] for block in json.load(open(sys.argv[1]))["blocks"]))' \
  "${MANIFEST}")
for BLOCK in ${BLOCKS}; do
  if [ -z "$(latest_checkpoint "${OUTPUT_DIR}/blocks/${BLOCK}")" ]; then
    bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" "${OUTPUT_DIR}/blocks/${BLOCK}" \
      --block "${MANIFEST}:${BLOCK}"
  fi
done

MERGED_DIR=${OUTPUT_DIR}/merged
python3 -m mapping.block_gaussians "${MANIFEST}" "${OUTPUT_DIR}/blocks" "${MERGED_DIR}"

if ! ls "${MERGED_DIR}"/videos/traj_*.mp4 >/dev/null 2>&1; then
  bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" "${MERGED_DIR}" \
    --ckpt "$(latest_checkpoint "${MERGED_DIR}")"
fi

if [ -z "${TEST_EVERY}" ]; then
  TEST_EVERY=$(python3 -c 'import sys; from gsplat_server.parameters import load_parameters
print(load_parameters(sys.argv[1]).test_every)' "${BLOCK_PARAMETERS}")
fi
# Blocks are evaluated on the whole scene's test views, not only their own.
bash mapping/benchmark/evaluate_sweep.sh "${OUTPUT_DIR}/blocks" "${TEST_EVERY}" "${WORKSPACE_PATH}"
# Of the output folder's runs, only merged/ has a checkpoint.
bash mapping/benchmark/evaluate_sweep.sh "${OUTPUT_DIR}" "${TEST_EVERY}" "${WORKSPACE_PATH}"

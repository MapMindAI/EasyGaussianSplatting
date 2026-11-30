#!/usr/bin/env bash
# Container: train a large scene block by block (doc/block_training.md).
#
# Usage: scripts/gsplat_train_blocks.sh <workspace> [max_images] [block.proto.txt] [output_dir] [evaluate_every]
#
# Generates masks and depths enabled by the parameters, then partitions sparse/0
# into tree blocks of at most max_images training images (default 4000) and
# writes one workspace per block, holding the poses of its images and the SfM
# points they observe. Each block is then trained in turn by gsplat_train.sh
# like any workspace, which merges its depth_points.ply from its own images.
# The merge carries each block's owned Gaussians into the scene's frame,
# concatenates and stitches them, then evaluates the merged model on the
# scene's test images; each block's run has already evaluated it on its own.
# No run renders a trajectory video. evaluate_sweep.sh finally evaluates
# every block and the merged model again on every evaluate_every-th image
# (default 8), most of which they trained on.
# Results go to <workspace>/block_training_<YYYYmmdd_HHMMSS>. A stage whose
# output exists is skipped, so passing an earlier run's folder as output_dir
# resumes it at the first unfinished block.
set -euo pipefail

cd "$(dirname "$0")/.."
WORKSPACE_PATH=${1:?usage: $0 <workspace> [max_images] [block.proto.txt] [output_dir] [evaluate_every]}
MAX_IMAGES=${2:-4000}
BLOCK_PARAMETERS=${3:-gsplat_server/config/gsplat_train_block.proto.txt}
OUTPUT_DIR=${4:-${WORKSPACE_PATH}/block_training_$(date +%Y%m%d_%H%M%S)}
EVALUATE_EVERY=${5:-8}
MANIFEST=${OUTPUT_DIR}/partition/tree.json
BLOCKS_DIR=${OUTPUT_DIR}/blocks
# Each block's run sits in its workspace, where merge.RUN_NAME finds it.
RUN_NAME=gsplat_output
echo "Block training output: ${OUTPUT_DIR}"

source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"

bash scripts/gsplat_segment.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}"
# Each block merges its own depth cloud, so the scene needs only the depths.
bash scripts/gsplat_depth.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" --skip-point-cloud

# Checkpoints are only written at the last step, so one means the run finished.
latest_checkpoint() {
  ls -v "$1"/ckpts/ckpt_*_rank0.pt 2>/dev/null | tail -n 1
}

# The scene's test images, held out of every block.
TEST_EVERY=$(python3 -c 'import sys; from gsplat_server.parameters import load_parameters
print(load_parameters(sys.argv[1]).test_every)' "${BLOCK_PARAMETERS}")

if [ ! -f "${MANIFEST}" ]; then
  python3 -m mapping.block.partition "${WORKSPACE_PATH}/sparse/0" "${OUTPUT_DIR}/partition" \
    --method tree --max-images "${MAX_IMAGES}"
fi
python3 -m mapping.block.workspaces "${WORKSPACE_PATH}" "${MANIFEST}" "${BLOCKS_DIR}" "${TEST_EVERY}"

BLOCKS=$(python3 -c 'import json, sys; print(*(block["name"] for block in json.load(open(sys.argv[1]))["blocks"]))' \
  "${MANIFEST}")
for BLOCK in ${BLOCKS}; do
  if [ -z "$(latest_checkpoint "${BLOCKS_DIR}/${BLOCK}/${RUN_NAME}")" ]; then
    bash scripts/gsplat_train.sh "${BLOCKS_DIR}/${BLOCK}" "${BLOCK_PARAMETERS}" "${BLOCKS_DIR}/${BLOCK}/${RUN_NAME}" \
      --disable_video
  fi
done

MERGED_DIR=${OUTPUT_DIR}/merged
python3 -m mapping.block.merge "${WORKSPACE_PATH}" "${MANIFEST}" "${BLOCKS_DIR}" "${MERGED_DIR}"

if ! compgen -G "${MERGED_DIR}/stats/val_step*.json" >/dev/null; then
  bash scripts/gsplat_train.sh "${WORKSPACE_PATH}" "${BLOCK_PARAMETERS}" "${MERGED_DIR}" \
    --ckpt "$(latest_checkpoint "${MERGED_DIR}")" --disable_video
fi

for BLOCK in ${BLOCKS}; do
  bash mapping/benchmark/evaluate_sweep.sh "${BLOCKS_DIR}/${BLOCK}" "${EVALUATE_EVERY}"
done
# Of the output folder's runs, only merged/ has a checkpoint.
bash mapping/benchmark/evaluate_sweep.sh "${OUTPUT_DIR}" "${EVALUATE_EVERY}" "${WORKSPACE_PATH}"

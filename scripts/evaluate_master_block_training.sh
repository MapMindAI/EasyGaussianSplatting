#!/usr/bin/env bash
# Temporary: evaluate a master block training run (coarse + fine-tuned
# blocks, e.g. block_training_20261129_083859) the way evaluate_sweep.sh evaluates this
# branch's, so the two can be compared.
#
# Usage (in the container): scripts/evaluate_master_block_training.sh <workspace> --output-dir <block_training_dir>
#                                                                       [--evaluate-every N]
#
# Evaluates coarse/ and merged/ on the whole scene at every --evaluate-every-th image
# (default 8) into <run>/renders_test_every_<N>/, metrics only. Each block in
# blocks/ is evaluated, with the frozen coarse Gaussians around it, on every
# --evaluate-every-th of its own images (evaluate_master_block_training.py).
# Master's runs all share the scene workspace's normalized frame.
set -euo pipefail

cd "$(dirname "$0")/.."
USAGE="usage: $0 <workspace> --output-dir <block_training_dir> [--evaluate-every N]"
WORKSPACE_PATH=${1:?${USAGE}}
shift
OUTPUT_DIR=
TEST_EVERY=8
while [ $# -gt 0 ]; do
  case "$1" in
    --output-dir) OUTPUT_DIR=${2:?${USAGE}}; shift ;;
    --evaluate-every) TEST_EVERY=${2:?${USAGE}}; shift ;;
    *) echo "${USAGE}" >&2; exit 1 ;;
  esac
  shift
done
if [ -z "${OUTPUT_DIR}" ]; then
  echo "${USAGE}" >&2
  exit 1
fi
OUTPUT_DIR=${OUTPUT_DIR%/}

source scripts/gsplat_env.sh
export PYTHONPATH="$PWD"
export PYTORCH_ALLOC_CONF=expandable_segments:True

log() {
  echo "[evaluate_master_block_training $(date '+%Y-%m-%d %H:%M:%S')] $*"
}

# Master names the merged checkpoint ckpt_merged.pt, so evaluate_sweep.sh's glob misses it.
# With a block name, evaluates on that block's images only.
evaluate() {
  local run_dir=$1 checkpoint=$2 block=${3:-}
  local output_dir=${run_dir}/renders_test_every_${TEST_EVERY}
  if compgen -G "${output_dir}/stats/val_step*.json" >/dev/null; then
    log "${run_dir}: already evaluated, skipping"
    return
  fi
  log "${run_dir}: evaluating ${checkpoint} at every ${TEST_EVERY}th image"
  local started=$(date +%s)
  mkdir -p "${output_dir}"
  printf '%s\n\ntest_every: %s\n' "$(cat "${run_dir}/cfg.proto.txt")" "${TEST_EVERY}" >"${output_dir}/cfg.proto.txt"
  local trainer=(mapping/train_gsplat_with_masks.py)
  if [ -n "${block}" ]; then
    trainer=(scripts/evaluate_master_block_training.py evaluate "${WORKSPACE_PATH}" "${MANIFEST}" "${block}"
             "${SCENE_TEST_EVERY}" "${TEST_EVERY}" --)
  fi
  python3 "${trainer[@]}" default \
    --job_parameters "${output_dir}/cfg.proto.txt" \
    --data_dir "${WORKSPACE_PATH}" \
    --antialiased \
    --disable_viewer \
    --disable_video \
    --skip_render_images \
    --ckpt "${checkpoint}" \
    --result_dir "${output_dir}" \
    2>&1 | tee "${output_dir}/evaluate.log"
  find "${output_dir}" -mindepth 1 -type d -empty -delete
  log "${run_dir}: done in $(( $(date +%s) - started )) s"
}

COARSE_CHECKPOINT=$(ls -v "${OUTPUT_DIR}"/coarse/ckpts/ckpt_*_rank0.pt | tail -n 1)
evaluate "${OUTPUT_DIR}/coarse" "${COARSE_CHECKPOINT}"
evaluate "${OUTPUT_DIR}/merged" "${OUTPUT_DIR}/merged/ckpts/ckpt_merged.pt"

MANIFEST=${OUTPUT_DIR}/partition/tree.json
# The scene's test images, which no block trained on.
SCENE_TEST_EVERY=$(python3 -c 'import sys; from gsplat_server.parameters import load_parameters
print(load_parameters(sys.argv[1]).test_every)' "${OUTPUT_DIR}/coarse/cfg.proto.txt")
BLOCKS=$(python3 -c 'import json, sys; print(*(block["name"] for block in json.load(open(sys.argv[1]))["blocks"]))' \
  "${MANIFEST}")
for BLOCK in ${BLOCKS}; do
  BLOCK_DIR=${OUTPUT_DIR}/blocks/${BLOCK}
  if compgen -G "${BLOCK_DIR}/renders_test_every_${TEST_EVERY}/stats/val_step*.json" >/dev/null; then
    log "${BLOCK_DIR}: already evaluated, skipping"
    continue
  fi
  WITH_CONTEXT=${BLOCK_DIR}/ckpt_with_coarse_context.pt
  log "${BLOCK}: adding the frozen coarse Gaussians around it"
  python3 scripts/evaluate_master_block_training.py context "${MANIFEST}" "${COARSE_CHECKPOINT}" "${BLOCK_DIR}" \
    "${WITH_CONTEXT}"
  evaluate "${BLOCK_DIR}" "${WITH_CONTEXT}" "${BLOCK}"
  rm "${WITH_CONTEXT}"
done

log "Scores (PSNR / SSIM / LPIPS):"
for STATS in "${OUTPUT_DIR}"/{coarse,merged,blocks/*}/stats/val_step*.json \
    "${OUTPUT_DIR}"/{coarse,merged,blocks/*}/renders_test_every_"${TEST_EVERY}"/stats/val_step*.json; do
  [ -f "${STATS}" ] || continue
  SCORES=$(python3 -c 'import json, sys
print("{psnr:.2f} / {ssim:.3f} / {lpips:.3f}".format(**json.load(open(sys.argv[1]))))' "${STATS}")
  log "  ${SCORES}  ${STATS#"${OUTPUT_DIR}"/}"
done

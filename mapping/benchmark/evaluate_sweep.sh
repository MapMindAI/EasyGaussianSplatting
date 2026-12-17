#!/usr/bin/env bash
# Re-evaluate every training run directly under <runs_dir> (a sweep directory,
# or a workspace holding gsplat_output_* runs) from its final checkpoint with a
# new test_every, into <run>/renders_test_every_<N>/ (see doc/tools.md), with
# metrics only: no render images. A run trained with that test_every links its
# own stats/ there instead.
# The workspace defaults to <runs_dir> or its parent. Runs where gsplat_train.sh does.
set -euo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "Usage: $0 <sweep_dir | workspace> <test_every> [workspace]" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNS_DIR="$(cd "$1" && pwd)"
TEST_EVERY="$2"
WORKSPACE_PATH="${RUNS_DIR}"
if [ $# -eq 3 ]; then
  WORKSPACE_PATH="$(cd "$3" && pwd)"
elif [ ! -d "${WORKSPACE_PATH}/sparse" ]; then
  WORKSPACE_PATH="$(dirname "${RUNS_DIR}")"
fi

cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
source scripts/gsplat/gsplat_runs.sh
export PYTHONPATH="${REPO_ROOT}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

# A training run is a directory with ckpts/; the workspace's own folders have none.
RUN_DIRS=()
for run_dir in "${RUNS_DIR}"/*/; do
  if [ -d "${run_dir}ckpts" ]; then
    RUN_DIRS+=("${run_dir}")
  fi
done
index=0
for run_dir in "${RUN_DIRS[@]}"; do
  index=$((index + 1))
  name="[${index}/${#RUN_DIRS[@]}] $(basename "${run_dir}")"
  checkpoint="$(latest_checkpoint "${run_dir}")"
  if [ -z "${checkpoint}" ]; then
    echo "=== ${name}: failed or unfinished, skipping"
    continue
  fi
  if [ ! -f "${run_dir}cfg.proto.txt" ]; then
    echo "=== ${name}: no cfg.proto.txt, skipping"
    continue
  fi
  output_dir="${run_dir}renders_test_every_${TEST_EVERY}"
  if compgen -G "${output_dir}/stats/val_step*.json" >/dev/null; then
    echo "=== ${name}: already evaluated, skipping"
    continue
  fi
  # Training already evaluated this split.
  if grep -qx "test_every: ${TEST_EVERY}" "${run_dir}cfg.proto.txt" \
      && compgen -G "${run_dir}stats/val_step*.json" >/dev/null; then
    echo "=== ${name}: trained with test_every ${TEST_EVERY}, linking its stats"
    mkdir -p "${output_dir}"
    ln -sfn ../stats "${output_dir}/stats"
    continue
  fi

  echo "=== ${name}"
  mkdir -p "${output_dir}"
  # Older runs' configs use the names of since-renamed or removed JobParameters fields.
  printf '%s\n\ntest_every: %s\n' \
    "$(sed -e 's/^depth_lambda:/depth_lambda_begin:/' \
           -e 's/^floater_reg_weight:/opacity_reg_weight:/' \
           -e 's/^run_segmentation:/mask_people:/' \
           -e '/^mcmc_error_\(scoring_views\|scoring_resolution\|balanced_views\):/d' "${run_dir}cfg.proto.txt")" \
    "${TEST_EVERY}" >"${output_dir}/cfg.proto.txt"
  python3 mapping/train_gsplat_with_masks.py default \
    --job_parameters "${output_dir}/cfg.proto.txt" \
    --data_dir "${WORKSPACE_PATH}" \
    --antialiased \
    --disable_viewer \
    --disable_video \
    --skip_render_images \
    --ckpt "${checkpoint}" \
    --result_dir "${output_dir}" \
    2>&1 | tee "${output_dir}/evaluate.log" \
    || echo "=== ${name}: FAILED, see ${output_dir}/evaluate.log"
  # simple_trainer creates these for training; evaluation leaves them empty.
  find "${output_dir}" -mindepth 1 -type d -empty -delete
done

echo "Evaluations written to ${RUNS_DIR}/*/renders_test_every_${TEST_EVERY}"

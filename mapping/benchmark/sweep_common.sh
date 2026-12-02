#!/usr/bin/env bash
# Shared steps for the gsplat_train.sh sweeps. Source it; don't execute it.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Set WORKSPACE_PATH, PARAMETERS_FILE, and SWEEP_DIR=<workspace>/<sweep_name>.
# The caller sets SWEEP_RUN_COUNT, the number of train_sweep_run calls, for the
# progress, and SWEEP_TRAINER_FLAGS, the trainer flags every run gets.
# Usage: start_sweep <sweep_name> <workspace> [parameters.proto.txt]
start_sweep() {
  WORKSPACE_PATH="$(cd "$2" && pwd)"
  PARAMETERS_FILE="$(realpath "${3:-${REPO_ROOT}/gsplat_server/config/gsplat_train_defaults.proto.txt}")"
  SWEEP_DIR="${WORKSPACE_PATH}/$1"
  mkdir -p "${SWEEP_DIR}"
  SWEEP_RUN_INDEX=0
}

# Train ${SWEEP_DIR}/<name> from PARAMETERS_FILE and the given overrides, unless
# it was already evaluated or failed before. Its evaluation writes metrics only:
# saving each render image takes seconds.
# Usage: train_sweep_run <name> [field=value...]
train_sweep_run() {
  local name="$1"
  shift
  local run_dir="${SWEEP_DIR}/${name}"
  local start_seconds="${SECONDS}" status=0
  SWEEP_RUN_INDEX=$((SWEEP_RUN_INDEX + 1))
  local progress="[${SWEEP_RUN_INDEX}/${SWEEP_RUN_COUNT}]"
  if compgen -G "${run_dir}/stats/val_step*.json" >/dev/null; then
    echo "=== ${progress} ${name}: already evaluated, skipping"
    return
  fi
  # A run that exhausted the GPU fails the same way every time.
  if grep -qs '^exit_status [^0]' "${run_dir}/sweep_status.txt"; then
    echo "=== ${progress} ${name}: failed previously, skipping (rm -r ${run_dir} to retry)"
    return
  fi

  echo "=== ${progress} ${name}"
  mkdir -p "${run_dir}"
  bash "${REPO_ROOT}/scripts/gsplat_train.sh" "${WORKSPACE_PATH}" "${PARAMETERS_FILE}" "${run_dir}" \
    "$@" --skip_render_images "${SWEEP_TRAINER_FLAGS[@]}" || status=$?
  printf 'exit_status %d\nwall_seconds %d\n' \
    "${status}" "$((SECONDS - start_seconds))" >"${run_dir}/sweep_status.txt"
  if [ "${status}" -ne 0 ]; then
    echo "=== ${progress} ${name}: FAILED (exit ${status}), see ${run_dir}.log"
  fi
}

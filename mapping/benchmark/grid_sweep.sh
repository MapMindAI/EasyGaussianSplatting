#!/usr/bin/env bash
# Train one model per combination of JobParameters values through
# scripts/gsplat_train.sh, without render images, then evaluate every run
# at every --evaluate-every-th image (default 8) with evaluate_sweep.sh
# (see doc/tools.md). Runs where gsplat_train.sh does.
#
# Example: grid_sweep.sh <workspace> opacities_lr=0.1,0.05,0.01 min_opacity=0.01,0.1
# A value of a repeated field lists its entries joined by +: mcmc_prune_steps=10000+20000,15000
# Arguments from the first other --flag on, axes aside, go to every run's trainer.
set -euo pipefail

USAGE="Usage: $0 <workspace> [parameters.proto.txt] [--evaluate-every N] field=value[,value...] ... [trainer flags...]"
WORKSPACE_ARGUMENT=${1:?${USAGE}}
source "$(dirname "${BASH_SOURCE[0]}")/sweep_common.sh"
shift
EVALUATE_EVERY=8
ARGUMENTS=()
SWEEP_TRAINER_FLAGS=()
while [ $# -gt 0 ]; do
  if [ "$1" = --evaluate-every ]; then
    EVALUATE_EVERY=${2:?${USAGE}}
    shift 2
  elif [[ "$1" == --* || (${#SWEEP_TRAINER_FLAGS[@]} -gt 0 && "$1" != *=*) ]]; then
    SWEEP_TRAINER_FLAGS+=("$1")
    shift
  else
    ARGUMENTS+=("$1")
    shift
  fi
done
set -- "${ARGUMENTS[@]}"
if [ $# -eq 0 ]; then
  echo "${USAGE}" >&2
  exit 1
fi
PARAMETERS_ARGUMENT=()
if [[ "$1" != *=* ]]; then
  PARAMETERS_ARGUMENT=("$1")
  shift
fi
if [ $# -eq 0 ]; then
  echo "No field=value[,value...] axes given" >&2
  exit 1
fi
AXES=("$@")
start_sweep grid_sweep "${WORKSPACE_ARGUMENT}" "${PARAMETERS_ARGUMENT[@]}"
SWEEP_RUN_COUNT=1
for axis in "${AXES[@]}"; do
  IFS=',' read -ra values <<<"${axis#*=}"
  SWEEP_RUN_COUNT=$((SWEEP_RUN_COUNT * ${#values[@]}))
done

# Usage: train_combinations <axis index> <name so far> [field=value so far...]
train_combinations() {
  local index="$1" name="$2"
  shift 2
  if [ "${index}" -eq "${#AXES[@]}" ]; then
    train_sweep_run "${name}" "$@"
    return
  fi
  local field="${AXES[index]%%=*}" values value
  IFS=',' read -ra values <<<"${AXES[index]#*=}"
  for value in "${values[@]}"; do
    local setting="${value}"
    [[ "${value}" == *+* ]] && setting="[${value//+/, }]"
    train_combinations "$((index + 1))" "${name:+${name}__}${field}_${value}" "$@" \
      "${field}=${setting}"
  done
}

train_combinations 0 ""

bash "${REPO_ROOT}/mapping/benchmark/evaluate_sweep.sh" "${SWEEP_DIR}" "${EVALUATE_EVERY}" "${WORKSPACE_PATH}"
echo "Sweep written to ${SWEEP_DIR}"

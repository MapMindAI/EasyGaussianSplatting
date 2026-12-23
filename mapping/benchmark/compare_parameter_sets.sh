#!/usr/bin/env bash
# Train a workspace with each parameter set below, one after another, into
# <workspace>/parameter_comparison/<set>/, then compare them in
# <workspace>/parameter_comparison/index.html (see doc/tools.md): the best set
# differs between captures. A rerun skips finished sets.
# Runs where gsplat_train.sh does.
set -euo pipefail

USAGE="Usage: $0 <workspace> [field=value...] [trainer flags...]"
WORKSPACE_ARGUMENT=${1:?${USAGE}}
shift
if [ $# -gt 0 ] && [[ "$1" != --* && "$1" != *=* ]]; then
  echo "${USAGE}" >&2
  exit 1
fi
source "$(dirname "${BASH_SOURCE[0]}")/sweep_common.sh"

# "<name> field=value..." over config/gsplat_train_large.proto.txt.
PARAMETER_SETS=(
  "fast_opacity opacities_lr=0.005 min_opacity=0.01 mcmc_detail_split_enabled=false"
  "medium_opacity opacities_lr=0.002 min_opacity=0.005 mcmc_detail_split_enabled=false"
  "slow_opacity opacities_lr=0.001 min_opacity=0.005 mcmc_detail_split_enabled=false"
  "slow_opacity_view_dependent opacities_lr=0.001 min_opacity=0.005 sh_degree=2 mcmc_detail_split_enabled=false"
)
start_sweep parameter_comparison "${WORKSPACE_ARGUMENT}" "${REPO_ROOT}/config/gsplat_train_large.proto.txt"
SWEEP_RUN_COUNT=${#PARAMETER_SETS[@]}
SWEEP_TRAINER_FLAGS=("$@")

cd "${REPO_ROOT}"
source scripts/gsplat_env.sh
python3 -m mapping.benchmark.check_parameter_sets "${SWEEP_DIR}" "${PARAMETERS_FILE}" \
  "${PARAMETER_SETS[@]/%/ $*}"

RUN_DIRS=()
for parameter_set in "${PARAMETER_SETS[@]}"; do
  read -ra fields <<<"${parameter_set}"
  RUN_DIRS+=("${SWEEP_DIR}/${fields[0]}")
  train_sweep_run "${fields[@]}"
done

python3 -m mapping.benchmark.comparison_report "${SWEEP_DIR}" "${RUN_DIRS[@]}"

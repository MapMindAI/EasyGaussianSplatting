#!/usr/bin/env bash
# Train the detail-aware splitting experiments (doc/detail_split_mcmc.md)
# through scripts/gsplat_train.sh, evaluate every run at every 8th image with
# evaluate_sweep.sh, and write <sweep>/report.md. Runs where gsplat_train.sh does.
#
# Phases, run in this order:
#   smoke   S0 and S2 for 6000 iterations, into <workspace>/detail_split_mcmc_smoke
#   seeds   S0 and S2 at random_seed 42, 43, and 44, into <workspace>/detail_split_mcmc
#   matrix  S1, S3, and S4 below at seed 42, beside the seed runs
#   cap     S5 and S6 below, radius capped, at seed 42, beside the seed runs
# The base is gsplat_train_large.proto.txt with the Wuxi grid sweep's best
# learning rates; field=value arguments replace any value, for every run, in a
# sweep directory named after them, and arguments from the first --flag on go to
# every run's trainer.
#
# Example: detail_split_mcmc_sweep.sh /data/wuxi_chongansi_complete seeds cap_max=10000000 --cache_images_gpu
set -euo pipefail

USAGE="Usage: $0 <workspace> <smoke|seeds|matrix|cap> [parameters.proto.txt] [field=value...] [trainer flags...]"
WORKSPACE_ARGUMENT=${1:?${USAGE}}
PHASE=${2:?${USAGE}}
source "$(dirname "${BASH_SOURCE[0]}")/sweep_common.sh"
shift 2
PARAMETERS_ARGUMENT="${REPO_ROOT}/gsplat_server/config/gsplat_train_large.proto.txt"
if [ $# -gt 0 ] && [[ "$1" != *=* && "$1" != --* ]]; then
  PARAMETERS_ARGUMENT="$1"
  shift
fi
OVERRIDES=()
SWEEP_TRAINER_FLAGS=()
for argument in "$@"; do
  if [[ ${#SWEEP_TRAINER_FLAGS[@]} -eq 0 && "${argument}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
    OVERRIDES+=("${argument}")
  else
    SWEEP_TRAINER_FLAGS+=("${argument}")
  fi
done

# Wiki: Benchmark - Wuxi Chongansi Complete Grid Sweep, best run (sh 0, 30M Gaussians).
# The same base as the observation-scale sweep (#94), so its baselines can be linked here.
BASE=(means_lr=0.0001 scales_lr=0.005 opacities_lr=0.002 mcmc_prune_every=0)
OFF="mcmc_detail_split_enabled=false"
# Usage: on [field=value...], over the shipped defaults: fraction 0.5, radius 4 to uncapped, close weight 1.
on() {
  echo "mcmc_detail_split_enabled=true $*"
}

# Each entry is "<run name>|<space-separated field=value...>".
SWEEP_NAME=detail_split_mcmc
RUNS=("S0_baseline|${OFF}" "S2_fraction_0.5|$(on)")
PHASE_OVERRIDES=()
case "${PHASE}" in
  smoke)
    SWEEP_NAME=detail_split_mcmc_smoke
    PHASE_OVERRIDES=(iterations=6000 refine_stop_iter=5000)
    ;;
  seeds)
    for seed in 43 44; do
      RUNS+=("S0_baseline_seed${seed}|${OFF} random_seed=${seed}"
             "S2_fraction_0.5_seed${seed}|$(on) random_seed=${seed}")
    done
    ;;
  matrix)
    RUNS=(
      "S1_fraction_0.25|$(on mcmc_detail_split_fraction=0.25)"
      "S3_fraction_1.0|$(on mcmc_detail_split_fraction=1)"
      "S4_close_weight_0|$(on mcmc_detail_split_close_weight=0)"
    )
    ;;
  cap)
    RUNS=(
      "S5_max_radius_32|$(on mcmc_detail_split_max_radius=32)"
      "S6_max_radius_8|$(on mcmc_detail_split_max_radius=8)"
    )
    ;;
  *)
    echo "${USAGE}" >&2
    exit 1
    ;;
esac

# Overrides change every run, so they get their own directory: cap_max=10000000
# trains into detail_split_mcmc_cap_max_10000000.
for override in "${OVERRIDES[@]}"; do
  SWEEP_NAME+="_${override/=/_}"
done
start_sweep "${SWEEP_NAME}" "${WORKSPACE_ARGUMENT}" "${PARAMETERS_ARGUMENT}"
cd "${REPO_ROOT}"

SWEEP_RUN_COUNT=${#RUNS[@]}
for run in "${RUNS[@]}"; do
  read -ra experiment <<<"${run#*|}"
  train_sweep_run "${run%%|*}" "${BASE[@]}" "${PHASE_OVERRIDES[@]}" "${experiment[@]}" "${OVERRIDES[@]}"
done
bash mapping/benchmark/evaluate_sweep.sh "${SWEEP_DIR}" 8 "${WORKSPACE_PATH}"

source scripts/gsplat_env.sh
PYTHONPATH="${REPO_ROOT}" python3 -m mapping.benchmark.summarize_detail_split_mcmc \
  "${SWEEP_DIR}" --output "${SWEEP_DIR}/report.md"
